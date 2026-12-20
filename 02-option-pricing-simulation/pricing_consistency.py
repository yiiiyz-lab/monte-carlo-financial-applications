
"""
Pricing Consistency and Model Validation
========================================

Project: Option Pricing & Hedging Risk Simulation

Objectives
----------
1. Evaluate Monte Carlo pricing accuracy across market conditions.
2. Validate theoretical pricing properties and no-arbitrage bounds.
3. Examine model behavior under limiting conditions.
4. Generate reproducible research outputs.

Methodology
-----------
- One-factor-at-a-time scenario analysis
- Risk-neutral GBM simulation
- Common random numbers where simulation dimensions match
- Analytical European and geometric Asian benchmarks
- Shared-path statistical and numerical validation
"""

from itertools import product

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
    TRADING_DAYS,
    RANDOM_SEED,
    CONFIDENCE_LEVEL,
    SPOT_SCENARIOS,
    VOLATILITY_SCENARIOS,
    MATURITY_SCENARIOS,
    RESULTS_DIR,
)

from black_scholes import black_scholes_price

from gbm_simulation import simulate_gbm_paths

from monte_carlo_pricing import (
    calculate_european_payoff,
    estimate_discounted_payoff,
)

from asian_option_pricing import (
    calculate_average_prices,
    calculate_asian_payoff,
    geometric_asian_price,
)


# ============================================================
# 1. Validation Configuration
# ============================================================

NUMERICAL_TOLERANCE = 1e-8

Z_CRITICAL = norm.ppf(
    (1.0 + CONFIDENCE_LEVEL) / 2.0
)

PRODUCT_TYPES = (
    "european",
    "arithmetic",
    "geometric",
)

OPTION_TYPES = ("call", "put")


# ============================================================
# 2. Scenario Generation
# ============================================================

def generate_scenarios():
    """
    Generate one-factor-at-a-time pricing scenarios.

    Baseline parameters are retained for all factors
    except the selected scenario dimension.
    """

    scenario_definitions = [
        ("moneyness", "spot_price", SPOT_SCENARIOS),
        ("volatility", "volatility", VOLATILITY_SCENARIOS),
        ("maturity", "maturity_years", MATURITY_SCENARIOS),
    ]

    scenarios = []

    for dimension, parameter, values in scenario_definitions:

        for index, value in enumerate(values, start=1):

            scenario = {
                "scenario_id": f"{dimension}_{index:02d}",
                "scenario_dimension": dimension,
                "scenario_value": float(value),
                "spot_price": S0,
                "strike_price": K,
                "maturity_years": T,
                "risk_free_rate": RISK_FREE_RATE,
                "volatility": VOLATILITY,
                "dividend_yield": DIVIDEND_YIELD,
            }

            scenario[parameter] = float(value)

            scenario["moneyness"] = (
                scenario["spot_price"]
                / scenario["strike_price"]
            )

            scenario["n_steps"] = max(
                1,
                round(
                    scenario["maturity_years"]
                    * TRADING_DAYS
                ),
            )

            scenario["is_baseline"] = (
                np.isclose(scenario["spot_price"], S0)
                and np.isclose(scenario["volatility"], VOLATILITY)
                and np.isclose(scenario["maturity_years"], T)
            )

            scenarios.append(scenario)

    return pd.DataFrame(scenarios)


def get_scenario_key(scenario):
    """
    Identify unique pricing parameter combinations.

    Duplicate baseline scenarios can reuse cached results.
    """

    return (
        float(scenario["spot_price"]),
        float(scenario["strike_price"]),
        float(scenario["maturity_years"]),
        float(scenario["risk_free_rate"]),
        float(scenario["volatility"]),
        float(scenario["dividend_yield"]),
        int(scenario["n_steps"]),
    )


# ============================================================
# 3. Theoretical Reference Prices
# ============================================================

def calculate_expected_reference_prices(
    spot,
    maturity,
    rate,
    volatility,
    dividend_yield,
    n_steps,
):
    """
    Calculate risk-neutral expected reference prices.

    European: terminal underlying price.
    Arithmetic Asian: arithmetic average.
    Geometric Asian: geometric average.

    Monitoring excludes the initial spot price.
    """

    monitoring_times = np.linspace(
        maturity / n_steps,
        maturity,
        n_steps,
    )

    drift = rate - dividend_yield

    expected_terminal = spot * np.exp(
        drift * maturity
    )

    expected_arithmetic = np.mean(
        spot * np.exp(drift * monitoring_times)
    )

    mean_log_geometric = (
        np.log(spot)
        + (
            drift - 0.5 * volatility**2
        ) * monitoring_times.mean()
    )

    variance_log_geometric = (
        volatility**2
        * maturity
        * (n_steps + 1)
        * (2 * n_steps + 1)
        / (6 * n_steps**2)
    )

    expected_geometric = np.exp(
        mean_log_geometric
        + 0.5 * variance_log_geometric
    )

    return {
        "european": expected_terminal,
        "arithmetic": expected_arithmetic,
        "geometric": expected_geometric,
    }


def calculate_analytical_benchmark(
    product_type,
    option_type,
    scenario,
):
    """
    Return the analytical benchmark where available.
    """

    spot = scenario["spot_price"]
    strike = scenario["strike_price"]
    maturity = scenario["maturity_years"]
    rate = scenario["risk_free_rate"]
    volatility = scenario["volatility"]
    dividend = scenario["dividend_yield"]
    n_steps = int(scenario["n_steps"])

    if product_type == "european":

        return float(
            black_scholes_price(
                spot,
                strike,
                maturity,
                rate,
                volatility,
                q=dividend,
                option_type=option_type,
            )
        )

    if product_type == "geometric":

        return float(
            geometric_asian_price(
                spot,
                strike,
                maturity,
                rate,
                volatility,
                q=dividend,
                n_observations=n_steps,
                option_type=option_type,
            )
        )

    if product_type == "arithmetic":
        return np.nan

    raise ValueError(
        f"Unsupported product type: {product_type}"
    )


# ============================================================
# 4. Statistical Validation
# ============================================================

def calculate_statistical_comparison(
    estimate,
    benchmark,
    standard_error,
):
    """
    Compare a Monte Carlo estimate with a theoretical value.

    Statistical deviations are classified as REVIEW,
    rather than automatically treated as model failures.
    """

    if not np.isfinite(benchmark):

        return {
            "signed_error": np.nan,
            "absolute_error": np.nan,
            "relative_error_pct": np.nan,
            "z_score": np.nan,
            "ci_contains_benchmark": np.nan,
            "validation_status": "NOT_APPLICABLE",
        }

    signed_error = estimate - benchmark
    absolute_error = abs(signed_error)

    relative_error = (
        absolute_error / abs(benchmark) * 100
        if abs(benchmark) > NUMERICAL_TOLERANCE
        else np.nan
    )

    if standard_error <= 0:

        covered = (
            absolute_error <= NUMERICAL_TOLERANCE
        )

        z_score = 0.0 if covered else np.nan

    else:

        z_score = signed_error / standard_error

        covered = abs(z_score) <= Z_CRITICAL

    return {
        "signed_error": signed_error,
        "absolute_error": absolute_error,
        "relative_error_pct": relative_error,
        "z_score": z_score,
        "ci_contains_benchmark": bool(covered),
        "validation_status": (
            "PASS" if covered else "REVIEW"
        ),
    }


def make_validation_record(
    scenario_id,
    category,
    test_name,
    product_type,
    option_type,
    observed_value,
    reference_value,
    residual,
    tolerance,
    status,
    notes="",
):
    """
    Construct a standardized validation record.
    """

    return {
        "scenario_id": scenario_id,
        "validation_category": category,
        "test_name": test_name,
        "product_type": product_type,
        "option_type": option_type,
        "observed_value": observed_value,
        "reference_value": reference_value,
        "residual": residual,
        "tolerance": tolerance,
        "validation_status": status,
        "notes": notes,
    }


def numerical_check(
    scenario_id,
    test_name,
    residual,
    product_type="all",
    option_type="all",
    tolerance=NUMERICAL_TOLERANCE,
    notes="",
):
    """
    Validate a numerical identity or inequality.

    Residual must represent a non-negative error
    or the magnitude of an inequality violation.
    """

    passed = (
        np.isfinite(residual)
        and residual <= tolerance
    )

    return make_validation_record(
        scenario_id=scenario_id,
        category="numerical",
        test_name=test_name,
        product_type=product_type,
        option_type=option_type,
        observed_value=residual,
        reference_value=0.0,
        residual=residual,
        tolerance=tolerance,
        status="PASS" if passed else "FAIL",
        notes=notes,
    )


# ============================================================
# 5. Shared-Path Scenario Pricing
# ============================================================

def price_scenario(scenario):
    """
    Price six option contracts using shared GBM paths.

    Only summary statistics and validation records
    are returned to limit memory consumption.
    """

    scenario_id = scenario["scenario_id"]

    spot = scenario["spot_price"]
    strike = scenario["strike_price"]
    maturity = scenario["maturity_years"]
    rate = scenario["risk_free_rate"]
    volatility = scenario["volatility"]
    dividend = scenario["dividend_yield"]
    n_steps = int(scenario["n_steps"])

    discount_factor = np.exp(-rate * maturity)

    _, paths = simulate_gbm_paths(
        S0=spot,
        T=maturity,
        drift=rate - dividend,
        sigma=volatility,
        n_paths=N_PATHS,
        n_steps=n_steps,
        seed=RANDOM_SEED,
    )

    reference_prices = {
        "european": paths[:, -1].copy(),
        "arithmetic": calculate_average_prices(
            paths,
            averaging_method="arithmetic",
        ),
        "geometric": calculate_average_prices(
            paths,
            averaging_method="geometric",
        ),
    }

    del paths

    expected_references = (
        calculate_expected_reference_prices(
            spot=spot,
            maturity=maturity,
            rate=rate,
            volatility=volatility,
            dividend_yield=dividend,
            n_steps=n_steps,
        )
    )

    pricing_records = []
    validation_records = []
    payoff_cache = {}

    for product_type, option_type in product(
        PRODUCT_TYPES,
        OPTION_TYPES,
    ):

        reference = reference_prices[product_type]

        if product_type == "european":

            payoffs = calculate_european_payoff(
                reference,
                strike,
                option_type=option_type,
            )

        else:

            payoffs = calculate_asian_payoff(
                reference,
                strike,
                option_type=option_type,
            )

        payoff_cache[(product_type, option_type)] = (
            payoffs
        )

        estimate = estimate_discounted_payoff(
            payoffs,
            r=rate,
            T=maturity,
            confidence_level=CONFIDENCE_LEVEL,
        )

        benchmark = calculate_analytical_benchmark(
            product_type,
            option_type,
            scenario,
        )

        comparison = calculate_statistical_comparison(
            estimate=estimate["option_price"],
            benchmark=benchmark,
            standard_error=estimate["standard_error"],
        )

        record = {
            "product_type": product_type,
            "option_type": option_type,
            "n_paths": N_PATHS,
            "random_seed": RANDOM_SEED,
            "mean_reference_price": reference.mean(),
            "reference_price_std": reference.std(ddof=1),
            "expected_reference_price": (
                expected_references[product_type]
            ),
            "exercise_probability": np.mean(payoffs > 0),
            "analytical_price": benchmark,
            **estimate,
            **comparison,
        }

        pricing_records.append(record)

        # Analytical pricing comparison

        if np.isfinite(benchmark):

            validation_records.append(
                make_validation_record(
                    scenario_id=scenario_id,
                    category="statistical",
                    test_name="analytical_pricing_accuracy",
                    product_type=product_type,
                    option_type=option_type,
                    observed_value=estimate["option_price"],
                    reference_value=benchmark,
                    residual=comparison["signed_error"],
                    tolerance=estimate["ci_half_width"],
                    status=comparison["validation_status"],
                    notes="Nominal confidence interval comparison",
                )
            )

        # Non-negative payoff

        validation_records.append(
            numerical_check(
                scenario_id,
                "non_negative_payoff",
                max(0.0, -float(payoffs.min())),
                product_type,
                option_type,
            )
        )

        # Strict sample-based pricing bounds

        sample_mean = reference.mean()

        if option_type == "call":

            sample_lower = discount_factor * max(
                sample_mean - strike,
                0.0,
            )

            sample_upper = (
                discount_factor * sample_mean
            )

        else:

            sample_lower = discount_factor * max(
                strike - sample_mean,
                0.0,
            )

            sample_upper = discount_factor * strike

        price = estimate["option_price"]

        sample_violation = max(
            sample_lower - price,
            price - sample_upper,
            0.0,
        )

        validation_records.append(
            numerical_check(
                scenario_id,
                "sample_based_pricing_bounds",
                sample_violation,
                product_type,
                option_type,
            )
        )

        # Population-based theoretical bounds

        expected_reference = (
            expected_references[product_type]
        )

        if option_type == "call":

            population_lower = discount_factor * max(
                expected_reference - strike,
                0.0,
            )

            population_upper = (
                discount_factor * expected_reference
            )

        else:

            population_lower = discount_factor * max(
                strike - expected_reference,
                0.0,
            )

            population_upper = discount_factor * strike

        population_violation = max(
            population_lower - estimate["ci_upper"],
            estimate["ci_lower"] - population_upper,
            0.0,
        )

        validation_records.append(
            make_validation_record(
                scenario_id=scenario_id,
                category="statistical",
                test_name="population_pricing_bounds",
                product_type=product_type,
                option_type=option_type,
                observed_value=price,
                reference_value=np.nan,
                residual=population_violation,
                tolerance=NUMERICAL_TOLERANCE,
                status=(
                    "PASS"
                    if population_violation
                    <= NUMERICAL_TOLERANCE
                    else "REVIEW"
                ),
                notes=(
                    f"Lower={population_lower:.8f}; "
                    f"Upper={population_upper:.8f}; "
                    "CI overlap with theoretical bounds"
                ),
            )
        )

    # --------------------------------------------------------
    # Put-call parity validation
    # --------------------------------------------------------

    for product_type in PRODUCT_TYPES:

        call_payoffs = payoff_cache[
            (product_type, "call")
        ]

        put_payoffs = payoff_cache[
            (product_type, "put")
        ]

        reference = reference_prices[product_type]

        paired_difference = (
            call_payoffs - put_payoffs
        )

        pathwise_residual = np.max(
            np.abs(
                paired_difference
                - (reference - strike)
            )
        )

        validation_records.append(
            numerical_check(
                scenario_id,
                "pathwise_put_call_parity",
                float(pathwise_residual),
                product_type,
            )
        )

        parity_estimate = estimate_discounted_payoff(
            paired_difference,
            r=rate,
            T=maturity,
            confidence_level=CONFIDENCE_LEVEL,
        )

        theoretical_parity = discount_factor * (
            expected_references[product_type]
            - strike
        )

        parity_comparison = (
            calculate_statistical_comparison(
                parity_estimate["option_price"],
                theoretical_parity,
                parity_estimate["standard_error"],
            )
        )

        validation_records.append(
            make_validation_record(
                scenario_id=scenario_id,
                category="statistical",
                test_name="population_put_call_parity",
                product_type=product_type,
                option_type="call_put",
                observed_value=(
                    parity_estimate["option_price"]
                ),
                reference_value=theoretical_parity,
                residual=(
                    parity_comparison["signed_error"]
                ),
                tolerance=(
                    parity_estimate["ci_half_width"]
                ),
                status=(
                    parity_comparison["validation_status"]
                ),
                notes="Paired payoff estimator",
            )
        )

    # --------------------------------------------------------
    # Arithmetic-geometric ordering
    # --------------------------------------------------------

    average_violation = np.max(
        np.maximum(
            reference_prices["geometric"]
            - reference_prices["arithmetic"],
            0.0,
        )
    )

    call_violation = np.max(
        np.maximum(
            payoff_cache[("geometric", "call")]
            - payoff_cache[("arithmetic", "call")],
            0.0,
        )
    )

    put_violation = np.max(
        np.maximum(
            payoff_cache[("arithmetic", "put")]
            - payoff_cache[("geometric", "put")],
            0.0,
        )
    )

    for test_name, violation, option_type in [
        (
            "arithmetic_geometric_average_ordering",
            average_violation,
            "all",
        ),
        (
            "arithmetic_geometric_call_ordering",
            call_violation,
            "call",
        ),
        (
            "arithmetic_geometric_put_ordering",
            put_violation,
            "put",
        ),
    ]:

        validation_records.append(
            numerical_check(
                scenario_id,
                test_name,
                float(violation),
                "asian",
                option_type,
            )
        )

    return pricing_records, validation_records


# ============================================================
# 6. Scenario Execution and Caching
# ============================================================

def run_pricing_scenarios(scenarios):
    """
    Execute all scenario groups.

    Reuse results for identical parameter combinations.
    """

    pricing_results = []
    validation_results = []

    scenario_cache = {}

    for scenario in scenarios.to_dict("records"):

        scenario_id = scenario["scenario_id"]

        key = get_scenario_key(scenario)

        if key not in scenario_cache:

            print(f"  Simulating: {scenario_id}")

            scenario_cache[key] = price_scenario(
                scenario
            )

        else:

            print(f"  Reusing cached result: {scenario_id}")

        pricing_records, validation_records = (
            scenario_cache[key]
        )

        for record in pricing_records:

            pricing_results.append({
                **scenario,
                **record,
            })

        for record in validation_records:

            validation_results.append({
                **record,
                "scenario_id": scenario_id,
                "scenario_dimension": (
                    scenario["scenario_dimension"]
                ),
                "scenario_value": (
                    scenario["scenario_value"]
                ),
            })

    return (
        pd.DataFrame(pricing_results),
        pd.DataFrame(validation_results),
    )


# ============================================================
# 7. Cross-Scenario Pricing Properties
# ============================================================

def validate_cross_scenario_properties(results):
    """
    Validate pricing properties across parameter grids.

    Spot monotonicity is checked for all product types.

    Volatility monotonicity is enforced only for
    analytical European prices.

    Maturity sensitivity is diagnostic, not a
    universal monotonicity requirement.
    """

    records = []

    spot_results = results[
        results["scenario_dimension"] == "moneyness"
    ]

    for product_type, option_type in product(
        PRODUCT_TYPES,
        OPTION_TYPES,
    ):

        subset = spot_results[
            (spot_results["product_type"] == product_type)
            & (spot_results["option_type"] == option_type)
        ].sort_values("spot_price")

        price_changes = np.diff(
            subset["option_price"].to_numpy()
        )

        if option_type == "call":

            violation = np.max(
                np.maximum(-price_changes, 0.0)
            )

        else:

            violation = np.max(
                np.maximum(price_changes, 0.0)
            )

        records.append(
            numerical_check(
                "cross_scenario",
                "spot_price_monotonicity",
                float(violation),
                product_type,
                option_type,
                notes=(
                    "Shared random shocks across spot scenarios"
                ),
            )
        )

        # Spot convexity using adjacent secant slopes

        spots = subset["spot_price"].to_numpy()
        prices = subset["option_price"].to_numpy()

        slopes = np.diff(prices) / np.diff(spots)

        convexity_violation = np.max(
            np.maximum(-np.diff(slopes), 0.0)
        )

        records.append(
            numerical_check(
                "cross_scenario",
                "spot_price_convexity",
                float(convexity_violation),
                product_type,
                option_type,
            )
        )

    volatility_results = results[
        (results["scenario_dimension"] == "volatility")
        & (results["product_type"] == "european")
    ]

    for option_type in OPTION_TYPES:

        subset = volatility_results[
            volatility_results["option_type"]
            == option_type
        ].sort_values("volatility")

        analytical_changes = np.diff(
            subset["analytical_price"].to_numpy()
        )

        violation = np.max(
            np.maximum(-analytical_changes, 0.0)
        )

        records.append(
            numerical_check(
                "cross_scenario",
                "analytical_volatility_monotonicity",
                float(violation),
                "european",
                option_type,
            )
        )

    return pd.DataFrame(records)


# ============================================================
# 8. Boundary Condition Validation
# ============================================================

def validate_boundary_conditions():
    """
    Validate limiting pricing behavior.

    Near-zero volatility is compared with deterministic
    risk-neutral pricing.

    Near-zero maturity is compared with intrinsic value.
    """

    records = []

    boundary_scenarios = [
        {
            "scenario_id": "near_zero_volatility",
            "spot_price": S0,
            "strike_price": K,
            "maturity_years": T,
            "risk_free_rate": RISK_FREE_RATE,
            "volatility": 1e-8,
            "dividend_yield": DIVIDEND_YIELD,
            "n_steps": max(1, round(T * TRADING_DAYS)),
        },
        {
            "scenario_id": "near_zero_maturity",
            "spot_price": S0,
            "strike_price": K,
            "maturity_years": 1e-8,
            "risk_free_rate": RISK_FREE_RATE,
            "volatility": VOLATILITY,
            "dividend_yield": DIVIDEND_YIELD,
            "n_steps": 1,
        },
    ]

    for scenario in boundary_scenarios:

        scenario_id = scenario["scenario_id"]

        print(f"  Boundary scenario: {scenario_id}")

        pricing_records, scenario_checks = (
            price_scenario(scenario)
        )

        records.extend(scenario_checks)

        spot = scenario["spot_price"]
        strike = scenario["strike_price"]
        maturity = scenario["maturity_years"]
        rate = scenario["risk_free_rate"]
        dividend = scenario["dividend_yield"]
        n_steps = scenario["n_steps"]

        deterministic_references = (
            calculate_expected_reference_prices(
                spot=spot,
                maturity=maturity,
                rate=rate,
                volatility=0.0,
                dividend_yield=dividend,
                n_steps=n_steps,
            )
        )

        for record in pricing_records:

            product_type = record["product_type"]
            option_type = record["option_type"]

            price = record["option_price"]

            if scenario_id == "near_zero_volatility":

                reference = deterministic_references[
                    product_type
                ]

                intrinsic = (
                    max(reference - strike, 0.0)
                    if option_type == "call"
                    else max(strike - reference, 0.0)
                )

                benchmark = (
                    np.exp(-rate * maturity) * intrinsic
                )

                tolerance = 1e-5

            else:

                benchmark = (
                    max(spot - strike, 0.0)
                    if option_type == "call"
                    else max(strike - spot, 0.0)
                )

                tolerance = 0.002

            error = abs(price - benchmark)

            records.append(
                make_validation_record(
                    scenario_id=scenario_id,
                    category="boundary",
                    test_name="limiting_price_consistency",
                    product_type=product_type,
                    option_type=option_type,
                    observed_value=price,
                    reference_value=benchmark,
                    residual=error,
                    tolerance=tolerance,
                    status=(
                        "PASS"
                        if np.isfinite(error)
                        and error <= tolerance
                        else "FAIL"
                    ),
                    notes="Approximate limiting-value check",
                )
            )

        # Single observation at maturity must reproduce
        # the European Monte Carlo price.

        if n_steps == 1:

            price_lookup = {
                (
                    record["product_type"],
                    record["option_type"],
                ): record["option_price"]
                for record in pricing_records
            }

            for product_type, option_type in product(
                ("arithmetic", "geometric"),
                OPTION_TYPES,
            ):

                residual = abs(
                    price_lookup[
                        (product_type, option_type)
                    ]
                    - price_lookup[
                        ("european", option_type)
                    ]
                )

                records.append(
                    numerical_check(
                        scenario_id,
                        "single_observation_european_limit",
                        residual,
                        product_type,
                        option_type,
                    )
                )

    return pd.DataFrame(records)


# ============================================================
# 9. Summary Statistics
# ============================================================

def summarize_pricing_consistency(results):
    """
    Aggregate pricing accuracy by scenario dimension,
    product type and option type.

    Overall summaries exclude duplicate baseline records.
    """

    benchmark_results = results[
        results["analytical_price"].notna()
    ].copy()

    parameter_columns = [
        "spot_price",
        "strike_price",
        "maturity_years",
        "risk_free_rate",
        "volatility",
        "dividend_yield",
        "n_steps",
        "product_type",
        "option_type",
    ]

    unique_results = benchmark_results.drop_duplicates(
        subset=parameter_columns
    ).copy()

    unique_results["scenario_dimension"] = "overall_unique"

    summary_input = pd.concat(
        [benchmark_results, unique_results],
        ignore_index=True,
    )

    summary_records = []

    group_columns = [
        "scenario_dimension",
        "product_type",
        "option_type",
    ]

    for group_key, group in summary_input.groupby(
        group_columns,
        sort=False,
    ):

        dimension, product_type, option_type = group_key

        errors = group["signed_error"].to_numpy()

        z_scores = group["z_score"].to_numpy()

        finite_z = z_scores[np.isfinite(z_scores)]

        n_comparisons = len(group)

        n_pass = int(
            (group["validation_status"] == "PASS").sum()
        )

        n_review = int(
            (group["validation_status"] == "REVIEW").sum()
        )

        summary_records.append({
            "scenario_dimension": dimension,
            "product_type": product_type,
            "option_type": option_type,
            "n_comparisons": n_comparisons,
            "mean_signed_error": np.mean(errors),
            "mean_absolute_error": np.mean(np.abs(errors)),
            "rmse": np.sqrt(np.mean(errors**2)),
            "max_absolute_error": np.max(np.abs(errors)),
            "mean_relative_error_pct": (
                group["relative_error_pct"].mean()
            ),
            "mean_standard_error": (
                group["standard_error"].mean()
            ),
            "mean_z_score": (
                np.mean(finite_z)
                if finite_z.size
                else np.nan
            ),
            "max_absolute_z_score": (
                np.max(np.abs(finite_z))
                if finite_z.size
                else np.nan
            ),
            "n_pass": n_pass,
            "n_review": n_review,
            "coverage_rate": n_pass / n_comparisons,
            "nominal_confidence_level": CONFIDENCE_LEVEL,
        })

    return pd.DataFrame(summary_records)


# ============================================================
# 10. Console Reporting
# ============================================================

def print_research_summary(
    scenarios,
    results,
    validation,
    summary,
):
    """
    Display key research findings and validation outcomes.
    """

    print("\n" + "=" * 72)
    print("PRICING CONSISTENCY RESEARCH SUMMARY")
    print("=" * 72)

    unique_scenarios = {
        get_scenario_key(scenario)
        for scenario in scenarios.to_dict("records")
    }

    print(f"Scenario records: {len(scenarios)}")
    print(f"Unique parameter combinations: {len(unique_scenarios)}")
    print(f"Pricing results: {len(results)}")

    print(
        "Analytical comparisons: "
        f"{results['analytical_price'].notna().sum()}"
    )

    print(
        "Arithmetic Asian estimates: "
        f"{(results['product_type'] == 'arithmetic').sum()}"
    )

    print("\nANALYTICAL PRICING ACCURACY")
    print("-" * 72)

    overall = summary[
        summary["scenario_dimension"] == "overall_unique"
    ]

    display_columns = [
        "product_type",
        "option_type",
        "n_comparisons",
        "mean_absolute_error",
        "rmse",
        "max_absolute_z_score",
        "n_review",
        "coverage_rate",
    ]

    print(
        overall[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nVALIDATION STATUS BY CATEGORY")
    print("-" * 72)

    status_table = pd.crosstab(
        validation["validation_category"],
        validation["validation_status"],
    )

    print(status_table.to_string())

    print("\nSTATISTICAL REVIEW ITEMS")
    print("-" * 72)

    review_items = validation[
        validation["validation_status"] == "REVIEW"
    ]

    review_columns = [
        "scenario_id",
        "test_name",
        "product_type",
        "option_type",
        "residual",
        "tolerance",
    ]

    if review_items.empty:

        print("No statistical review items.")

    else:

        print(
            review_items[review_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:.8f}",
            )
        )

    print("\nNUMERICAL OR BOUNDARY FAILURES")
    print("-" * 72)

    failures = validation[
        validation["validation_status"] == "FAIL"
    ]

    if failures.empty:

        print("No numerical or boundary failures.")

    else:

        print(
            failures[review_columns].to_string(
                index=False
            )
        )

    total_comparisons = overall["n_comparisons"].sum()
    total_pass = overall["n_pass"].sum()

    coverage = (
        total_pass / total_comparisons
        if total_comparisons
        else np.nan
    )

    print("\nOVERALL UNIQUE-SCENARIO COVERAGE")
    print("-" * 72)

    print(f"Analytical comparisons: {total_comparisons}")
    print(f"Within confidence interval: {total_pass}")
    print(f"Empirical coverage: {coverage:.2%}")
    print(f"Nominal coverage: {CONFIDENCE_LEVEL:.2%}")

    print(
        "\nNote: scenario comparisons are correlated "
        "because of common random numbers."
    )

    print(
        "Coverage is descriptive and is not an "
        "independent binomial test."
    )


# ============================================================
# 11. Main Research Pipeline
# ============================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 72)
    print("OPTION PRICING CONSISTENCY VALIDATION")
    print("=" * 72)

    print(f"Simulation paths: {N_PATHS:,}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.2%}")
    print(f"Critical Z-score: {Z_CRITICAL:.6f}")

    # Step 1: Scenario generation

    print("\n[1/6] Generating pricing scenarios...")

    scenarios = generate_scenarios()

    # Step 2: Scenario pricing

    print("\n[2/6] Running Monte Carlo pricing scenarios...")

    results, scenario_validation = (
        run_pricing_scenarios(scenarios)
    )

    # Step 3: Cross-scenario validation

    print("\n[3/6] Validating cross-scenario properties...")

    cross_validation = (
        validate_cross_scenario_properties(results)
    )

    # Step 4: Boundary validation

    print("\n[4/6] Validating limiting conditions...")

    boundary_validation = (
        validate_boundary_conditions()
    )

    validation = pd.concat(
        [
            scenario_validation,
            cross_validation,
            boundary_validation,
        ],
        ignore_index=True,
    )

    # Step 5: Summary statistics

    print("\n[5/6] Calculating summary statistics...")

    summary = summarize_pricing_consistency(
        results
    )

    # Step 6: Export results

    print("\n[6/6] Exporting research results...")

    outputs = {
        "pricing_consistency_results.csv": results,
        "pricing_consistency_validation.csv": validation,
        "pricing_consistency_summary.csv": summary,
    }

    for filename, dataframe in outputs.items():

        output_path = RESULTS_DIR / filename

        dataframe.to_csv(
            output_path,
            index=False,
        )

        print(
            f"  Saved: {filename} "
            f"| Shape: {dataframe.shape}"
        )

    print_research_summary(
        scenarios,
        results,
        validation,
        summary,
    )

    print("\n" + "=" * 72)

    if (validation["validation_status"] == "FAIL").any():

        print("FINAL STATUS: NUMERICAL REVIEW REQUIRED")

    elif (validation["validation_status"] == "REVIEW").any():

        print("FINAL STATUS: STATISTICAL REVIEW REQUIRED")

    else:

        print("FINAL STATUS: ALL VALIDATION CHECKS PASSED")

    print("=" * 72)


if __name__ == "__main__":
    main()
