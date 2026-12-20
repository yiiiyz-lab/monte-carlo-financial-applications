
"""
Monte Carlo Convergence Analysis
================================

Research objectives
-------------------
1. Evaluate pricing convergence across simulation sample sizes.
2. Assess pricing robustness across multiple random seeds.
3. Estimate empirical Monte Carlo convergence rates.
4. Investigate rare-event sampling for deep OTM options.
5. Establish a plain Monte Carlo benchmark for variance reduction.
"""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import norm, linregress

from config import (
    S0,
    K,
    T,
    RISK_FREE_RATE,
    VOLATILITY,
    DIVIDEND_YIELD,
    N_STEPS,
    CONVERGENCE_PATHS,
    VALIDATION_SEEDS,
    CONFIDENCE_LEVEL,
    RESULTS_DIR,
)

from black_scholes import (
    black_scholes_price,
    calculate_d1_d2,
)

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
# 1. Research Configuration
# ============================================================

DEEP_OTM_SPOT = 70.0

SAMPLE_SIZES = sorted(set(CONVERGENCE_PATHS))
RANDOM_SEEDS = list(VALIDATION_SEEDS)

THEORETICAL_CONVERGENCE_RATE = -0.5
NUMERICAL_TOLERANCE = 1e-10

Z_CRITICAL = norm.ppf(
    (1.0 + CONFIDENCE_LEVEL) / 2.0
)


# ============================================================
# 2. Contract Definitions and Analytical Benchmarks
# ============================================================

def generate_contracts():
    """
    Define option contracts used in the convergence study.

    Returns
    -------
    list of dict
        Contract specifications, analytical prices,
        and theoretical exercise probabilities.
    """

    contracts = []

    specifications = [
        ("european_call", "european", "call", S0),
        ("european_put", "european", "put", S0),
        ("geometric_call", "geometric", "call", S0),
        ("geometric_put", "geometric", "put", S0),
        (
            "deep_otm_geometric_call",
            "geometric",
            "call",
            DEEP_OTM_SPOT,
        ),
    ]

    for contract_id, product_type, option_type, spot in specifications:

        if product_type == "european":

            analytical_price = black_scholes_price(
                spot,
                K,
                T,
                RISK_FREE_RATE,
                VOLATILITY,
                DIVIDEND_YIELD,
                option_type=option_type,
            )

            _, d2 = calculate_d1_d2(
                spot,
                K,
                T,
                RISK_FREE_RATE,
                VOLATILITY,
                DIVIDEND_YIELD,
            )

            exercise_probability = (
                norm.cdf(d2)
                if option_type == "call"
                else norm.cdf(-d2)
            )

        else:

            analytical_price = geometric_asian_price(
                spot,
                K,
                T,
                RISK_FREE_RATE,
                VOLATILITY,
                DIVIDEND_YIELD,
                n_observations=N_STEPS,
                option_type=option_type,
            )

            # Distribution of the discrete geometric average.
            mean_monitoring_time = (
                T * (N_STEPS + 1) / (2 * N_STEPS)
            )

            log_average_mean = (
                np.log(spot)
                + (
                    RISK_FREE_RATE
                    - DIVIDEND_YIELD
                    - 0.5 * VOLATILITY**2
                )
                * mean_monitoring_time
            )

            log_average_variance = (
                VOLATILITY**2
                * T
                * (N_STEPS + 1)
                * (2 * N_STEPS + 1)
                / (6 * N_STEPS**2)
            )

            d = (
                log_average_mean - np.log(K)
            ) / np.sqrt(log_average_variance)

            exercise_probability = (
                norm.cdf(d)
                if option_type == "call"
                else norm.cdf(-d)
            )

        contracts.append({
            "contract_id": contract_id,
            "product_type": product_type,
            "option_type": option_type,
            "spot_price": float(spot),
            "strike_price": float(K),
            "maturity_years": float(T),
            "risk_free_rate": float(RISK_FREE_RATE),
            "volatility": float(VOLATILITY),
            "dividend_yield": float(DIVIDEND_YIELD),
            "moneyness": float(spot / K),
            "n_steps": int(N_STEPS),
            "analytical_price": float(analytical_price),
            "theoretical_exercise_probability": float(
                exercise_probability
            ),
            "is_rare_event_case": (
                contract_id == "deep_otm_geometric_call"
            ),
        })

    return contracts


# ============================================================
# 3. Shared GBM Simulation and Payoff Generation
# ============================================================

def simulate_discounted_payoffs(contracts, n_paths, seed):
    """
    Generate one maximum-size GBM simulation per seed.

    All contracts share the same underlying random shocks.
    Deep OTM geometric averages are obtained by spot scaling.

    Returns
    -------
    dict
        Discounted payoff arrays indexed by contract ID.

    dict
        Shared simulation and payoff preparation timings.
    """

    simulation_start = perf_counter()

    _, paths = simulate_gbm_paths(
        S0=S0,
        T=T,
        drift=RISK_FREE_RATE - DIVIDEND_YIELD,
        sigma=VOLATILITY,
        n_paths=n_paths,
        n_steps=N_STEPS,
        seed=seed,
    )

    simulation_seconds = (
        perf_counter() - simulation_start
    )

    preparation_start = perf_counter()

    terminal_prices = paths[:, -1].copy()

    geometric_averages = calculate_average_prices(
        paths,
        averaging_method="geometric",
    )

    # Release the full path matrix before pricing.
    del paths

    discount_factor = np.exp(
        -RISK_FREE_RATE * T
    )

    discounted_payoffs = {}

    for contract in contracts:

        contract_id = contract["contract_id"]
        product_type = contract["product_type"]
        option_type = contract["option_type"]

        spot_scale = contract["spot_price"] / S0

        if product_type == "european":

            reference_prices = (
                terminal_prices * spot_scale
            )

            payoffs = calculate_european_payoff(
                reference_prices,
                K,
                option_type=option_type,
            )

        else:

            reference_prices = (
                geometric_averages * spot_scale
            )

            payoffs = calculate_asian_payoff(
                reference_prices,
                K,
                option_type=option_type,
            )

        discounted_payoffs[contract_id] = (
            discount_factor * payoffs
        )

    preparation_seconds = (
        perf_counter() - preparation_start
    )

    timing = {
        "shared_simulation_seconds": simulation_seconds,
        "shared_payoff_preparation_seconds": preparation_seconds,
    }

    return discounted_payoffs, timing


# ============================================================
# 4. Nested Sample Evaluation
# ============================================================

def evaluate_sample(
    discounted_payoffs,
    contract,
    n_paths,
    seed,
):
    """
    Evaluate a nested prefix of discounted payoff observations.

    Pricing statistics reuse the existing generic Monte Carlo
    estimator. Since the observations are already discounted,
    r=0 and T=0 are used to avoid double discounting.
    """

    start = perf_counter()

    if n_paths < 2:
        raise ValueError(
            "At least two simulation paths are required."
        )

    if n_paths > len(discounted_payoffs):
        raise ValueError(
            "Requested sample exceeds available paths."
        )

    sample = discounted_payoffs[:n_paths]

    statistics = estimate_discounted_payoff(
        sample,
        r=0.0,
        T=0.0,
        confidence_level=CONFIDENCE_LEVEL,
    )

    option_price = float(statistics["option_price"])
    standard_error = float(statistics["standard_error"])

    ci_lower = float(statistics["ci_lower"])
    ci_upper = float(statistics["ci_upper"])

    analytical_price = contract["analytical_price"]

    signed_error = option_price - analytical_price
    absolute_error = abs(signed_error)

    relative_error_pct = (
        100.0 * absolute_error / abs(analytical_price)
        if analytical_price != 0
        else np.nan
    )

    relative_standard_error_pct = (
        100.0 * standard_error / abs(option_price)
        if option_price != 0
        else np.nan
    )

    positive_payoff_count = int(
        np.count_nonzero(sample > 0)
    )

    zero_payoff_count = (
        n_paths - positive_payoff_count
    )

    exercise_probability = (
        positive_payoff_count / n_paths
    )

    expected_positive_payoff_count = (
        n_paths
        * contract["theoretical_exercise_probability"]
    )

    theoretical_zero_payoff_probability = np.exp(
        n_paths
        * np.log1p(
            -contract["theoretical_exercise_probability"]
        )
    )

    all_zero_payoffs = (
        positive_payoff_count == 0
    )

    degenerate_ci = (
        standard_error == 0.0
    )

    ci_contains_benchmark = bool(
        ci_lower <= analytical_price <= ci_upper
    )

    if degenerate_ci:

        z_score = np.nan
        validation_status = "DEGENERATE"

    else:

        z_score = signed_error / standard_error

        validation_status = (
            "PASS"
            if ci_contains_benchmark
            else "REVIEW"
        )

    evaluation_seconds = (
        perf_counter() - start
    )

    return {
        **contract,
        "n_paths": int(n_paths),
        "random_seed": int(seed),
        "option_price": option_price,
        "discounted_payoff_std": float(
            statistics["discounted_payoff_std"]
        ),
        "standard_error": standard_error,
        "confidence_level": CONFIDENCE_LEVEL,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "ci_half_width": float(
            statistics["ci_half_width"]
        ),
        "ci_width": float(statistics["ci_width"]),
        "signed_error": signed_error,
        "absolute_error": absolute_error,
        "relative_error_pct": relative_error_pct,
        "relative_standard_error_pct": (
            relative_standard_error_pct
        ),
        "z_score": z_score,
        "ci_contains_benchmark": ci_contains_benchmark,
        "positive_payoff_count": positive_payoff_count,
        "zero_payoff_count": zero_payoff_count,
        "exercise_probability": exercise_probability,
        "expected_positive_payoff_count": (
            expected_positive_payoff_count
        ),
        "theoretical_zero_payoff_probability": (
            theoretical_zero_payoff_probability
        ),
        "all_zero_payoffs": all_zero_payoffs,
        "degenerate_ci": degenerate_ci,
        "validation_status": validation_status,
        "sample_evaluation_seconds": evaluation_seconds,
    }


# ============================================================
# 5. Multiple-Seed Convergence Experiments
# ============================================================

def run_convergence_experiments(contracts):
    """
    Execute nested Monte Carlo experiments across random seeds.
    """

    if not SAMPLE_SIZES or min(SAMPLE_SIZES) < 2:
        raise ValueError("Invalid convergence sample sizes.")

    if len(RANDOM_SEEDS) < 2:
        raise ValueError("At least two random seeds are required.")

    if len(set(RANDOM_SEEDS)) != len(RANDOM_SEEDS):
        raise ValueError("Random seeds must be unique.")

    max_paths = max(SAMPLE_SIZES)

    records = []

    print("\nRunning convergence experiments...")

    for seed in RANDOM_SEEDS:

        print(
            f"\nSeed {seed}: "
            f"simulating {max_paths:,} GBM paths"
        )

        discounted_payoffs, timing = (
            simulate_discounted_payoffs(
                contracts=contracts,
                n_paths=max_paths,
                seed=seed,
            )
        )

        for contract in contracts:

            contract_id = contract["contract_id"]

            payoff_array = discounted_payoffs[
                contract_id
            ]

            for n_paths in SAMPLE_SIZES:

                record = evaluate_sample(
                    discounted_payoffs=payoff_array,
                    contract=contract,
                    n_paths=n_paths,
                    seed=seed,
                )

                record.update({
                    "maximum_simulated_paths": max_paths,
                    **timing,
                })

                records.append(record)

        print(
            "Shared GBM simulation time: "
            f"{timing['shared_simulation_seconds']:.3f}s"
        )

        print(
            "Shared payoff preparation time: "
            f"{timing['shared_payoff_preparation_seconds']:.3f}s"
        )

        print(
            f"Completed {len(contracts) * len(SAMPLE_SIZES)} "
            "pricing experiments."
        )

        del discounted_payoffs

    return pd.DataFrame(records)


# ============================================================
# 6. Aggregated Convergence Statistics
# ============================================================

def summarize_convergence(results):
    """
    Aggregate pricing accuracy and estimator stability
    across independent random seeds.
    """

    records = []

    grouped = results.groupby(
        ["contract_id", "n_paths"],
        sort=False,
    )

    for (contract_id, n_paths), group in grouped:

        first = group.iloc[0]

        prices = group["option_price"].to_numpy()
        errors = group["signed_error"].to_numpy()
        standard_errors = group["standard_error"].to_numpy()

        analytical_price = float(
            first["analytical_price"]
        )

        mean_price = np.mean(prices)

        mean_standard_error = np.mean(
            standard_errors
        )

        empirical_rmse = np.sqrt(
            np.mean(errors**2)
        )

        empirical_std = np.std(
            prices,
            ddof=1,
        )

        relative_rmse_pct = (
            100.0 * empirical_rmse / abs(analytical_price)
            if analytical_price != 0
            else np.nan
        )

        relative_mean_se_pct = (
            100.0 * mean_standard_error / abs(mean_price)
            if mean_price != 0
            else np.nan
        )

        nondegenerate = group.loc[
            ~group["degenerate_ci"]
        ]

        conditional_coverage = (
            nondegenerate["ci_contains_benchmark"].mean()
            if len(nondegenerate) > 0
            else np.nan
        )

        records.append({
            "contract_id": contract_id,
            "product_type": first["product_type"],
            "option_type": first["option_type"],
            "spot_price": first["spot_price"],
            "strike_price": first["strike_price"],
            "is_rare_event_case": first["is_rare_event_case"],
            "n_paths": int(n_paths),
            "n_seeds": len(group),
            "analytical_price": analytical_price,
            "mean_option_price": mean_price,
            "min_option_price": np.min(prices),
            "max_option_price": np.max(prices),
            "mean_signed_error": np.mean(errors),
            "mean_absolute_error": np.mean(
                np.abs(errors)
            ),
            "empirical_rmse": empirical_rmse,
            "relative_rmse_pct": relative_rmse_pct,
            "empirical_price_std": empirical_std,
            "mean_standard_error": mean_standard_error,
            "relative_mean_se_pct": relative_mean_se_pct,
            "mean_ci_width": group["ci_width"].mean(),
            "mean_ci_half_width": group["ci_half_width"].mean(),
            "coverage_rate": group[
                "ci_contains_benchmark"
            ].mean(),
            "nondegenerate_coverage_rate": conditional_coverage,
            "nominal_confidence_level": CONFIDENCE_LEVEL,
            "mean_exercise_probability": group[
                "exercise_probability"
            ].mean(),
            "theoretical_exercise_probability": first[
                "theoretical_exercise_probability"
            ],
            "mean_positive_payoff_count": group[
                "positive_payoff_count"
            ].mean(),
            "min_positive_payoff_count": group[
                "positive_payoff_count"
            ].min(),
            "max_positive_payoff_count": group[
                "positive_payoff_count"
            ].max(),
            "expected_positive_payoff_count": first[
                "expected_positive_payoff_count"
            ],
            "theoretical_zero_payoff_probability": first[
                "theoretical_zero_payoff_probability"
            ],
            "n_all_zero_samples": int(
                group["all_zero_payoffs"].sum()
            ),
            "n_degenerate_ci": int(
                group["degenerate_ci"].sum()
            ),
            "n_pass": int(
                (group["validation_status"] == "PASS").sum()
            ),
            "n_review": int(
                (group["validation_status"] == "REVIEW").sum()
            ),
            "mean_sample_evaluation_seconds": group[
                "sample_evaluation_seconds"
            ].mean(),
        })

    summary = pd.DataFrame(records)

    # Normalize precision metrics relative to the smallest
    # sample size for each option contract.
    baseline = (
        summary.loc[
            summary["n_paths"] == min(SAMPLE_SIZES),
            [
                "contract_id",
                "mean_standard_error",
                "empirical_rmse",
            ],
        ]
        .rename(columns={
            "mean_standard_error": "baseline_mean_se",
            "empirical_rmse": "baseline_rmse",
        })
    )

    summary = summary.merge(
        baseline,
        on="contract_id",
        how="left",
        validate="many_to_one",
    )

    summary["normalized_mean_se"] = (
        summary["mean_standard_error"]
        / summary["baseline_mean_se"].replace(0, np.nan)
    )

    summary["normalized_rmse"] = (
        summary["empirical_rmse"]
        / summary["baseline_rmse"].replace(0, np.nan)
    )

    summary["theoretical_normalized_error"] = (
        summary["n_paths"] / min(SAMPLE_SIZES)
    ) ** THEORETICAL_CONVERGENCE_RATE

    return summary


# ============================================================
# 7. Log-Log Convergence Rate Estimation
# ============================================================

def estimate_convergence_rates(summary):
    """
    Estimate descriptive convergence slopes using:

        log(metric) = intercept + slope * log(n_paths)

    Regression results are descriptive because nested
    sample sizes are statistically dependent.
    """

    metrics = [
        "mean_standard_error",
        "empirical_rmse",
        "empirical_price_std",
    ]

    records = []

    for contract_id, group in summary.groupby(
        "contract_id",
        sort=False,
    ):

        group = group.sort_values("n_paths")

        for metric in metrics:

            valid = group.loc[
                np.isfinite(group[metric])
                & (group[metric] > 0)
            ]

            n_observations = len(valid)

            slope = np.nan
            intercept = np.nan
            r_squared = np.nan

            if n_observations >= 3:

                log_paths = np.log(
                    valid["n_paths"].to_numpy(dtype=float)
                )

                log_metric = np.log(
                    valid[metric].to_numpy(dtype=float)
                )

                if np.ptp(log_metric) > 0:

                    regression = linregress(
                        log_paths,
                        log_metric,
                    )

                    slope = regression.slope
                    intercept = regression.intercept

                    r_squared = (
                        regression.rvalue**2
                    )

            records.append({
                "contract_id": contract_id,
                "metric": metric,
                "is_rare_event_case": bool(
                    group["is_rare_event_case"].iloc[0]
                ),
                "n_observations": n_observations,
                "n_excluded_observations": (
                    len(group) - n_observations
                ),
                "min_paths_used": (
                    int(valid["n_paths"].min())
                    if n_observations > 0
                    else np.nan
                ),
                "max_paths_used": (
                    int(valid["n_paths"].max())
                    if n_observations > 0
                    else np.nan
                ),
                "estimated_slope": slope,
                "theoretical_slope": (
                    THEORETICAL_CONVERGENCE_RATE
                ),
                "slope_deviation": (
                    slope - THEORETICAL_CONVERGENCE_RATE
                ),
                "absolute_slope_deviation": abs(
                    slope - THEORETICAL_CONVERGENCE_RATE
                ),
                "intercept": intercept,
                "r_squared": r_squared,
                "regression_status": (
                    "ESTIMATED"
                    if np.isfinite(slope)
                    else "NOT_ESTIMATED"
                ),
            })

    return pd.DataFrame(records)


# ============================================================
# 8. Structural and Numerical Validation
# ============================================================

def validate_convergence_results(
    results,
    summary,
    rates,
    contracts,
):
    """
    Validate experiment completeness, statistical identities,
    nested sampling consistency, and aggregation integrity.

    Statistical convergence itself is evaluated descriptively,
    rather than requiring monotonic realized pricing errors.
    """

    checks = {}

    expected_rows = (
        len(contracts)
        * len(SAMPLE_SIZES)
        * len(RANDOM_SEEDS)
    )

    checks["experiment_record_count"] = (
        len(results) == expected_rows
    )

    checks["summary_record_count"] = (
        len(summary)
        == len(contracts) * len(SAMPLE_SIZES)
    )

    checks["regression_record_count"] = (
        len(rates) == len(contracts) * 3
    )

    checks["unique_experiment_keys"] = (
        not results.duplicated(
            subset=[
                "contract_id",
                "n_paths",
                "random_seed",
            ]
        ).any()
    )

    checks["complete_experiment_grid"] = (
        set(results["contract_id"])
        == {c["contract_id"] for c in contracts}
        and set(results["n_paths"]) == set(SAMPLE_SIZES)
        and set(results["random_seed"]) == set(RANDOM_SEEDS)
        and len(results) == expected_rows
        and checks["unique_experiment_keys"]
    )

    checks["finite_pricing_statistics"] = bool(
        np.isfinite(
            results[
                [
                    "option_price",
                    "analytical_price",
                    "standard_error",
                    "ci_lower",
                    "ci_upper",
                ]
            ].to_numpy()
        ).all()
    )

    checks["nonnegative_prices"] = bool(
        (results["option_price"] >= 0).all()
    )

    checks["nonnegative_standard_errors"] = bool(
        (results["standard_error"] >= 0).all()
    )

    checks["standard_error_identity"] = bool(
        np.allclose(
            results["standard_error"],
            results["discounted_payoff_std"]
            / np.sqrt(results["n_paths"]),
            atol=NUMERICAL_TOLERANCE,
            rtol=1e-9,
        )
    )

    checks["confidence_interval_width"] = bool(
        np.allclose(
            results["ci_width"],
            2 * Z_CRITICAL * results["standard_error"],
            atol=NUMERICAL_TOLERANCE,
            rtol=1e-9,
        )
    )

    checks["confidence_interval_center"] = bool(
        np.allclose(
            (
                results["ci_lower"]
                + results["ci_upper"]
            ) / 2,
            results["option_price"],
            atol=NUMERICAL_TOLERANCE,
            rtol=1e-9,
        )
    )

    checks["payoff_count_reconciliation"] = bool(
        (
            results["positive_payoff_count"]
            + results["zero_payoff_count"]
            == results["n_paths"]
        ).all()
    )

    checks["exercise_probability_identity"] = bool(
        np.allclose(
            results["exercise_probability"],
            results["positive_payoff_count"]
            / results["n_paths"],
            atol=NUMERICAL_TOLERANCE,
        )
    )

    checks["all_zero_payoff_consistency"] = bool(
        (
            results["all_zero_payoffs"]
            == (results["positive_payoff_count"] == 0)
        ).all()
        and (
            results.loc[
                results["all_zero_payoffs"],
                ["option_price", "standard_error"],
            ] == 0
        ).all().all()
    )

    checks["degenerate_interval_consistency"] = bool(
        (
            results["degenerate_ci"]
            == (results["standard_error"] == 0)
        ).all()
        and (
            results.loc[
                results["degenerate_ci"],
                "validation_status",
            ] == "DEGENERATE"
        ).all()
    )

    nested_counts_valid = True
    nested_payoff_sums_valid = True

    for _, group in results.groupby(
        ["contract_id", "random_seed"]
    ):

        ordered = group.sort_values("n_paths")

        positive_counts = ordered[
            "positive_payoff_count"
        ].to_numpy()

        zero_counts = ordered[
            "zero_payoff_count"
        ].to_numpy()

        payoff_sums = (
            ordered["option_price"]
            * ordered["n_paths"]
        ).to_numpy()

        if (
            np.any(np.diff(positive_counts) < 0)
            or np.any(np.diff(zero_counts) < 0)
        ):
            nested_counts_valid = False

        if np.any(
            np.diff(payoff_sums) < -NUMERICAL_TOLERANCE
        ):
            nested_payoff_sums_valid = False

    checks["nested_payoff_count_consistency"] = (
        nested_counts_valid
    )

    checks["nested_payoff_sum_consistency"] = (
        nested_payoff_sums_valid
    )

    checks["summary_seed_count"] = bool(
        (
            summary["n_seeds"] == len(RANDOM_SEEDS)
        ).all()
    )

    checks["summary_rmse_decomposition"] = bool(
        np.allclose(
            summary["empirical_rmse"]**2,
            summary["mean_signed_error"]**2
            + (
                (summary["n_seeds"] - 1)
                / summary["n_seeds"]
            )
            * summary["empirical_price_std"]**2,
            atol=NUMERICAL_TOLERANCE,
            rtol=1e-9,
        )
    )

    checks["summary_status_reconciliation"] = bool(
        (
            summary["n_pass"]
            + summary["n_review"]
            + summary["n_degenerate_ci"]
            == summary["n_seeds"]
        ).all()
    )

    checks["coverage_rate_bounds"] = bool(
        summary["coverage_rate"].between(0, 1).all()
    )

    checks["regression_r_squared_bounds"] = bool(
        rates.loc[
            rates["regression_status"] == "ESTIMATED",
            "r_squared",
        ].between(0, 1).all()
    )

    return pd.DataFrame([
        {
            "validation_check": name,
            "validation_status": (
                "PASS" if passed else "FAIL"
            ),
        }
        for name, passed in checks.items()
    ])


# ============================================================
# 9. Research Summary
# ============================================================

def print_research_summary(
    results,
    summary,
    rates,
    validation,
):
    """
    Print the main research findings and validation results.
    """

    print("\n" + "=" * 76)
    print("MONTE CARLO CONVERGENCE ANALYSIS")
    print("=" * 76)

    print(f"\nSample sizes: {SAMPLE_SIZES}")
    print(f"Random seeds: {RANDOM_SEEDS}")
    print(f"Pricing experiment records: {len(results)}")
    print(f"Aggregated summary records: {len(summary)}")
    print(f"Convergence regression records: {len(rates)}")

    # --------------------------------------------------------
    # A. Maximum sample size results
    # --------------------------------------------------------

    print("\nA. PRICING ACCURACY AT MAXIMUM SAMPLE SIZE")
    print("-" * 76)

    final_summary = summary.loc[
        summary["n_paths"] == max(SAMPLE_SIZES)
    ]

    columns = [
        "contract_id",
        "analytical_price",
        "mean_option_price",
        "empirical_rmse",
        "mean_standard_error",
        "coverage_rate",
    ]

    print(
        final_summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    # --------------------------------------------------------
    # B. Estimated convergence rates
    # --------------------------------------------------------

    print("\nB. ESTIMATED CONVERGENCE RATES")
    print("-" * 76)

    slope_table = rates.pivot(
        index="contract_id",
        columns="metric",
        values="estimated_slope",
    )

    slope_table = slope_table.reindex(
        columns=[
            "mean_standard_error",
            "empirical_rmse",
            "empirical_price_std",
        ]
    )

    print(
        slope_table.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(
        "\nTheoretical convergence slope: "
        f"{THEORETICAL_CONVERGENCE_RATE:.2f}"
    )

    # --------------------------------------------------------
    # C. Precision improvement
    # --------------------------------------------------------

    print("\nC. STANDARD ERROR REDUCTION")
    print("-" * 76)

    for contract_id, group in summary.groupby(
        "contract_id",
        sort=False,
    ):

        ordered = group.sort_values("n_paths")

        initial_se = ordered[
            "mean_standard_error"
        ].iloc[0]

        final_se = ordered[
            "mean_standard_error"
        ].iloc[-1]

        reduction_pct = (
            100.0 * (1 - final_se / initial_se)
            if initial_se > 0
            else np.nan
        )

        print(
            f"{contract_id:<30} "
            f"{initial_se:.6f} -> {final_se:.6f} "
            f"({reduction_pct:.2f}% reduction)"
        )

    theoretical_reduction = 100 * (
        1 - np.sqrt(
            min(SAMPLE_SIZES) / max(SAMPLE_SIZES)
        )
    )

    print(
        "\nTheoretical standard error reduction: "
        f"{theoretical_reduction:.2f}%"
    )

    # --------------------------------------------------------
    # D. Rare-event diagnostics
    # --------------------------------------------------------

    print("\nD. RARE-EVENT SAMPLING DIAGNOSTICS")
    print("-" * 76)

    rare_event_summary = summary.loc[
        summary["is_rare_event_case"]
    ]

    rare_columns = [
        "n_paths",
        "mean_option_price",
        "relative_rmse_pct",
        "relative_mean_se_pct",
        "mean_positive_payoff_count",
        "expected_positive_payoff_count",
        "n_all_zero_samples",
        "coverage_rate",
    ]

    print(
        rare_event_summary[rare_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    zero_samples = results.loc[
        results["all_zero_payoffs"]
    ]

    if not zero_samples.empty:

        print("\nAll-zero payoff samples detected:")

        print(
            zero_samples[
                [
                    "contract_id",
                    "n_paths",
                    "random_seed",
                    "option_price",
                    "standard_error",
                    "analytical_price",
                    "validation_status",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

    else:

        print("\nNo all-zero payoff samples detected.")

    # --------------------------------------------------------
    # E. Computational timing
    # --------------------------------------------------------

    print("\nE. COMPUTATIONAL TIMING")
    print("-" * 76)

    shared_timing = results.drop_duplicates(
        subset="random_seed"
    )

    print(
        "Total shared GBM simulation time: "
        f"{shared_timing['shared_simulation_seconds'].sum():.3f}s"
    )

    print(
        "Total shared payoff preparation time: "
        f"{shared_timing['shared_payoff_preparation_seconds'].sum():.3f}s"
    )

    print(
        "Total nested sample evaluation time: "
        f"{results['sample_evaluation_seconds'].sum():.3f}s"
    )

    # --------------------------------------------------------
    # F. Validation results
    # --------------------------------------------------------

    print("\nF. STRUCTURAL AND NUMERICAL VALIDATION")
    print("-" * 76)

    print(validation.to_string(index=False))

    n_pass = int(
        (validation["validation_status"] == "PASS").sum()
    )

    n_fail = int(
        (validation["validation_status"] == "FAIL").sum()
    )

    print(
        f"\nValidation checks: "
        f"{n_pass}/{len(validation)} PASS"
    )

    print("\nPricing confidence interval diagnostics:")

    print(
        results["validation_status"]
        .value_counts()
        .to_string()
    )

    if n_fail == 0:

        print(
            "\nFINAL STATUS: "
            "STRUCTURAL AND NUMERICAL VALIDATION PASSED"
        )

    else:

        print(
            "\nFINAL STATUS: "
            "STRUCTURAL OR NUMERICAL VALIDATION FAILED"
        )

    print(
        "Statistical convergence and rare-event accuracy "
        "require separate research interpretation."
    )


# ============================================================
# 10. Main Research Pipeline
# ============================================================

def main():

    total_start = perf_counter()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    contracts = generate_contracts()

    results = run_convergence_experiments(
        contracts
    )

    summary = summarize_convergence(
        results
    )

    rates = estimate_convergence_rates(
        summary
    )

    validation = validate_convergence_results(
        results,
        summary,
        rates,
        contracts,
    )

    print_research_summary(
        results,
        summary,
        rates,
        validation,
    )

    if (
        validation["validation_status"] == "FAIL"
    ).any():

        raise RuntimeError(
            "Convergence validation failed. "
            "Research outputs were not exported."
        )

    outputs = {
        "convergence_results.csv": results,
        "convergence_summary.csv": summary,
        "convergence_rate_estimates.csv": rates,
    }

    print("\nG. RESEARCH OUTPUTS")
    print("-" * 76)

    for filename, dataframe in outputs.items():

        output_path = RESULTS_DIR / filename

        dataframe.to_csv(
            output_path,
            index=False,
        )

        print(
            f"{filename}: "
            f"{dataframe.shape[0]} rows, "
            f"{dataframe.shape[1]} columns"
        )

    total_seconds = perf_counter() - total_start

    print(
        f"\nTotal execution time: "
        f"{total_seconds:.3f}s"
    )

    print("\nConvergence analysis completed.")
    print("=" * 76)


if __name__ == "__main__":
    main()
