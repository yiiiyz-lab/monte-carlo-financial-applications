
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import (
    S0, K, T, RISK_FREE_RATE, VOLATILITY, DIVIDEND_YIELD,
    N_STEPS, CONFIDENCE_LEVEL, VALIDATION_SEEDS, RESULTS_DIR,
)
from gbm_simulation import simulate_gbm_paths
from black_scholes import black_scholes_price
from monte_carlo_pricing import (
    calculate_european_payoff, estimate_discounted_payoff,
)
from asian_option_pricing import (
    calculate_average_prices, calculate_asian_payoff, geometric_asian_price,
)

BUDGETS = (10_000, 50_000, 100_000)
SHIFTS = (0.0, 1.0, 2.0, 3.0, 4.0)
PILOT_FRACTION = 0.10
RARE_SPOT = 70.0
R = RISK_FREE_RATE
Q = DIVIDEND_YIELD
SIGMA = VOLATILITY
DISCOUNT = np.exp(-R * T)
CRITICAL_Z = norm.ppf((1 + CONFIDENCE_LEVEL) / 2)

CONTRACTS = tuple(
    f"{product}_{side}"
    for product in ("european", "arithmetic", "geometric")
    for side in ("call", "put")
)
CV_CONTRACTS = tuple(c for c in CONTRACTS if not c.startswith("geometric"))
RARE_CONTRACT = "deep_otm_geometric_call"


def analytical_benchmark(contract):
    """Arithmetic Asian contracts have no closed-form benchmark here."""
    if contract == RARE_CONTRACT:
        return float(geometric_asian_price(
            RARE_SPOT, K, T, R, SIGMA, q=Q,
            n_observations=N_STEPS, option_type="call",
        ))
    product, side = contract.split("_")
    if product == "european":
        return float(black_scholes_price(
            S0, K, T, R, SIGMA, q=Q, option_type=side,
        ))
    if product == "geometric":
        return float(geometric_asian_price(
            S0, K, T, R, SIGMA, q=Q,
            n_observations=N_STEPS, option_type=side,
        ))
    return np.nan


def discounted_payoff_vectors(paths):
    """Reuse the validated pricing functions; return one vector per contract."""
    terminal = paths[:, -1]
    arithmetic = calculate_average_prices(paths, averaging_method="arithmetic")
    geometric = calculate_average_prices(paths, averaging_method="geometric")
    result = {"discounted_stock": DISCOUNT * terminal}
    for side in ("call", "put"):
        result[f"european_{side}"] = DISCOUNT * calculate_european_payoff(
            terminal, K, option_type=side,
        )
        result[f"arithmetic_{side}"] = DISCOUNT * calculate_asian_payoff(
            arithmetic, K, option_type=side,
        )
        result[f"geometric_{side}"] = DISCOUNT * calculate_asian_payoff(
            geometric, K, option_type=side,
        )
    return result


def plain_path_payoffs(n_paths, seed):
    """Full risk-neutral GBM path simulation followed by payoff calculation."""
    _, paths = simulate_gbm_paths(
        S0, T, R - Q, SIGMA, n_paths, N_STEPS, seed=seed,
    )
    return discounted_payoff_vectors(paths)


def antithetic_path_payoffs(n_paths, seed):
    """Generate N/2 independent paths and their exact reflected GBM paths."""
    if n_paths < 4 or n_paths % 2:
        raise ValueError("Antithetic path budget must be even and at least 4.")

    time_grid, plus_paths = simulate_gbm_paths(
        S0, T, R - Q, SIGMA, n_paths // 2, N_STEPS, seed=seed,
    )
    # S+(t) * S-(t) = S0^2 * exp(2 * (r-q-sigma^2/2) * t).
    deterministic_product = S0**2 * np.exp(
        2.0 * (R - Q - 0.5 * SIGMA**2) * time_grid
    )
    minus_paths = deterministic_product[None, :] / plus_paths

    np.testing.assert_allclose(
        plus_paths[:8] * minus_paths[:8],
        np.broadcast_to(deterministic_product, plus_paths[:8].shape),
        rtol=1e-12, atol=1e-10,
    )

    return (
        discounted_payoff_vectors(plus_paths),
        discounted_payoff_vectors(minus_paths),
    )


def fit_control_beta(x_pilot, y_pilot):
    """Fit beta using only the independent pilot sample."""
    centered_x = x_pilot - np.mean(x_pilot)
    centered_y = y_pilot - np.mean(y_pilot)
    denominator = np.dot(centered_y, centered_y)
    if denominator == 0:
        return 0.0
    return float(np.dot(centered_x, centered_y) / denominator)


def apply_control(x, y, expected_y, beta):
    """All inputs are already discounted to valuation time."""
    return x - beta * (y - expected_y)


def correlation(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def estimate(samples):
    # Samples are discounted already. r=T=0 prevents double discounting.
    return estimate_discounted_payoff(
        samples, 0.0, 0.0, confidence_level=CONFIDENCE_LEVEL,
    )


def paired_diagnostic(method_units, comparison_units, reference):
    """Difference SE uses independent paired differences, not independent prices."""
    difference = method_units - comparison_units
    stats = estimate(difference)
    delta = stats["option_price"]
    se = stats["standard_error"]
    return {
        "paired_difference_reference": reference,
        "paired_price_difference": delta,
        "paired_difference_se": se,
        "paired_difference_z": delta / se if se > 0 else np.nan,
        "paired_difference_ci_lower": stats["ci_lower"],
        "paired_difference_ci_upper": stats["ci_upper"],
    }


def pricing_record(experiment, contract, method, n_paths, seed,
                   samples, runtime, runtime_scope, shift=0.0, **diagnostics):
    """Each sample is one independent estimator unit, not always one path."""
    stats = estimate(samples)
    price = float(stats["option_price"])
    se = float(stats["standard_error"])
    benchmark = analytical_benchmark(contract)

    if se == 0:
        status = "DEGENERATE"
    elif np.isnan(benchmark):
        status = "NO_ANALYTICAL_BENCHMARK"
    else:
        status = (
            "PASS" if stats["ci_lower"] <= benchmark <= stats["ci_upper"]
            else "REVIEW"
        )

    return {
        "experiment": experiment,
        "contract_id": contract,
        "method": method,
        "shift": shift,
        "n_paths": n_paths,
        "random_seed": seed,
        "n_independent_units": len(samples),
        "pilot_paths": 0,
        "n_pricing_paths": n_paths,
        "option_price": price,
        "analytical_price": benchmark,
        "signed_error": price - benchmark,
        "absolute_error": abs(price - benchmark),
        "relative_error_pct": (
            100 * abs(price - benchmark) / abs(benchmark)
            if np.isfinite(benchmark) and benchmark != 0 else np.nan
        ),
        "estimator_unit_std": stats["discounted_payoff_std"],
        "standard_error": se,
        "confidence_level": CONFIDENCE_LEVEL,
        "ci_lower": stats["ci_lower"],
        "ci_upper": stats["ci_upper"],
        "ci_half_width": stats["ci_half_width"],
        "z_score": (
            (price - benchmark) / se
            if se > 0 and np.isfinite(benchmark) else np.nan
        ),
        "validation_status": status,
        "runtime_seconds": runtime,
        "runtime_scope": runtime_scope,
        **diagnostics,
    }


def path_experiment(n_paths, seed):
    """Equal total path budgets for standard, antithetic and control variates."""
    rows = []
    start = perf_counter()
    plain = plain_path_payoffs(n_paths, seed)
    plain_runtime = perf_counter() - start

    start = perf_counter()
    plus, minus = antithetic_path_payoffs(n_paths, seed)
    paired = {c: 0.5 * (plus[c] + minus[c]) for c in CONTRACTS}
    av_runtime = perf_counter() - start
    half = n_paths // 2

    # CV reuses the plain simulation. Charge its full path batch PLUS all CV
    # adjustment work. Neither method gets free simulated control payoffs.
    start = perf_counter()
    n_pilot = max(2, int(n_paths * PILOT_FRACTION))
    if n_paths - n_pilot < 2:
        raise ValueError("At least two production observations are required.")

    controls = {}
    for contract in CV_CONTRACTS:
        side = contract.split("_")[1]
        x = plain[contract]
        if contract.startswith("european"):
            y = plain["discounted_stock"]
            expected_y = S0 * np.exp(-Q * T)
            control_name = "discounted_terminal_stock"
        else:
            y = plain[f"geometric_{side}"]
            expected_y = analytical_benchmark(f"geometric_{side}")
            control_name = f"discounted_geometric_{side}"

        beta = fit_control_beta(x[:n_pilot], y[:n_pilot])
        x_prod, y_prod = x[n_pilot:], y[n_pilot:]
        adjusted = apply_control(x_prod, y_prod, expected_y, beta)
        controls[contract] = (
            x_prod, y_prod, adjusted, beta, expected_y, control_name,
        )

    cv_runtime = plain_runtime + (perf_counter() - start)

    for c in CONTRACTS:
        np.testing.assert_allclose(
            plus[c], plain[c][:half], rtol=1e-11, atol=1e-10,
            err_msg="GBM engine does not preserve common-random-number prefixes.",
        )

        rows.append(pricing_record(
            "path_based", c, "plain", n_paths, seed,
            plain[c], plain_runtime, "shared_path_batch_preparation",
            n_positive_payoffs=int(np.count_nonzero(plain[c] > 0)),
            payoff_observations=n_paths,
        ))

        plain_pairs = 0.5 * (plain[c][:half] + plain[c][half:])
        rows.append(pricing_record(
            "path_based", c, "antithetic", n_paths, seed,
            paired[c], av_runtime, "shared_path_batch_preparation",
            payoff_correlation=correlation(plus[c], minus[c]),
            n_positive_payoffs=int(
                np.count_nonzero(plus[c] > 0) + np.count_nonzero(minus[c] > 0)
            ),
            payoff_observations=n_paths,
            **paired_diagnostic(paired[c], plain_pairs, "plain_equal_budget"),
        ))

        if c in controls:
            x_prod, y_prod, adjusted, beta, expected_y, name = controls[c]
            rows.append(pricing_record(
                "path_based", c, "control_variate", n_paths, seed,
                adjusted, cv_runtime, "shared_path_batch_preparation",
                pilot_paths=n_pilot,
                n_pricing_paths=n_paths - n_pilot,
                control_name=name,
                control_beta=beta,
                control_expected_value=expected_y,
                control_correlation=correlation(x_prod, y_prod),
                n_positive_payoffs=int(np.count_nonzero(x_prod > 0)),
                payoff_observations=len(x_prod),
                **paired_diagnostic(adjusted, x_prod, "plain_production_only"),
            ))

    return rows


def geometric_log_moments(spot):
    """Exact discrete geometric average, excluding S0, under GBM."""
    m = N_STEPS
    mean_time = T * (m + 1) / (2 * m)
    variance_time = T * (m + 1) * (2 * m + 1) / (6 * m**2)
    mean_log = np.log(spot) + (R - Q - 0.5 * SIGMA**2) * mean_time
    variance_log = SIGMA**2 * variance_time
    return mean_log, variance_log


def importance_samples(standard_normals, shift, mean_log, variance_log):
    """Sample N(shift,1) and restore N(0,1) by an exact likelihood ratio."""
    z = standard_normals + shift
    log_weight = -shift * z + 0.5 * shift**2
    weights = np.exp(log_weight)
    averages = np.exp(mean_log + np.sqrt(variance_log) * z)
    raw_payoff = DISCOUNT * np.maximum(averages - K, 0.0)
    return weights * raw_payoff, weights, raw_payoff


def effective_sample_size(values):
    total = np.sum(values)
    square_sum = np.dot(values, values)
    return float(total**2 / square_sum) if square_sum > 0 else 0.0


def importance_experiment(n_paths, seed):
    """Compare direct-sampling plain MC and shifted sampling, not full GBM."""
    rows = []
    mean_log, variance_log = geometric_log_moments(RARE_SPOT)
    threshold = (np.log(K) - mean_log) / np.sqrt(variance_log)
    theoretical_exercise = float(norm.sf(threshold))

    for shift in SHIFTS:
        start = perf_counter()
        # Same seed and N across shifts: common random numbers for comparisons.
        eps = np.random.default_rng(seed).standard_normal(n_paths)
        weighted, weights, raw = importance_samples(
            eps, shift, mean_log, variance_log,
        )
        runtime = perf_counter() - start

        positive = raw > 0
        total_payoff = np.sum(weighted)
        if shift == 0.0:
            np.testing.assert_array_equal(weights, np.ones(n_paths))
            np.testing.assert_array_equal(weighted, raw)

        rows.append(pricing_record(
            "rare_event_direct", RARE_CONTRACT,
            "plain" if shift == 0 else "importance_sampling",
            n_paths, seed, weighted, runtime, "direct_geometric_preparation",
            shift=shift,
            n_positive_payoffs=int(np.count_nonzero(positive)),
            payoff_observations=n_paths,
            proposal_exercise_probability=float(np.mean(positive)),
            theoretical_q_exercise_probability=theoretical_exercise,
            weighted_q_exercise_probability=float(np.mean(weights * positive)),
            mean_likelihood_weight=float(np.mean(weights)),
            max_likelihood_weight=float(np.max(weights)),
            likelihood_weight_ess=effective_sample_size(weights),
            weighted_payoff_ess=effective_sample_size(weighted),
            max_weighted_payoff_share=(
                float(np.max(weighted) / total_payoff)
                if total_payoff > 0 else np.nan
            ),
        ))

    return rows


def add_efficiency_metrics(results):
    keys = ["experiment", "contract_id", "n_paths", "random_seed"]
    baseline = results.loc[
        results["method"].eq("plain"),
        keys + ["standard_error", "runtime_seconds"],
    ].rename(columns={
        "standard_error": "baseline_se",
        "runtime_seconds": "baseline_runtime_seconds",
    })
    results = results.merge(baseline, on=keys, how="left", validate="many_to_one")
    se = results["standard_error"]
    base = results["baseline_se"]
    valid = (se > 0) & (base > 0)
    results["variance_reduction_ratio"] = (
        base.where(valid) / se.where(valid)
    )**2
    results["se_reduction_pct"] = 100 * (
        1 - se.where(valid) / base.where(valid)
    )
    results["equivalent_plain_paths"] = (
        results["n_paths"] * results["variance_reduction_ratio"]
    )
    results["variance_time_efficiency"] = (
        results["variance_reduction_ratio"]
        * results["baseline_runtime_seconds"] / results["runtime_seconds"]
    )
    return results


def summarize(results):
    keys = ["experiment", "contract_id", "method", "shift", "n_paths"]
    summaries = []
    for values, group in results.groupby(keys, sort=False):
        row = dict(zip(keys, values))
        benchmark = group["analytical_price"].iloc[0]
        mean_variance = float(np.mean(group["standard_error"]**2))
        base_variance = float(np.mean(group["baseline_se"]**2))
        runtime = float(group["runtime_seconds"].mean())
        base_runtime = float(group["baseline_runtime_seconds"].mean())
        # Ratio of mean estimated variances, not mean of noisy seed-wise ratios.
        vrr = base_variance / mean_variance if mean_variance > 0 and base_variance > 0 else np.nan
        status = group["validation_status"]
        row.update({
            "n_seeds": len(group),
            "analytical_price": benchmark,
            "mean_option_price": group["option_price"].mean(),
            "empirical_price_std": group["option_price"].std(ddof=1),
            "empirical_rmse": (
                np.sqrt(np.mean(group["signed_error"]**2))
                if np.isfinite(benchmark) else np.nan
            ),
            "mean_standard_error": group["standard_error"].mean(),
            "rms_standard_error": np.sqrt(mean_variance),
            "baseline_rms_standard_error": np.sqrt(base_variance),
            "variance_reduction_ratio": vrr,
            "se_reduction_pct": (
                100 * (1 - np.sqrt(mean_variance / base_variance))
                if mean_variance > 0 and base_variance > 0 else np.nan
            ),
            "equivalent_plain_paths": row["n_paths"] * vrr,
            "mean_runtime_seconds": runtime,
            "baseline_mean_runtime_seconds": base_runtime,
            "variance_time_efficiency": vrr * base_runtime / runtime,
            "coverage_rate": (
                float(status.eq("PASS").mean())
                if np.isfinite(benchmark) else np.nan
            ),
            "n_review": int(status.eq("REVIEW").sum()),
            "n_degenerate": int(status.eq("DEGENERATE").sum()),
            "n_no_benchmark": int(status.eq("NO_ANALYTICAL_BENCHMARK").sum()),
        })
        for col in (
            "payoff_correlation", "control_beta", "control_correlation",
            "paired_price_difference", "paired_difference_se",
            "n_positive_payoffs", "proposal_exercise_probability",
            "theoretical_q_exercise_probability", "weighted_q_exercise_probability",
            "mean_likelihood_weight", "likelihood_weight_ess",
            "weighted_payoff_ess", "max_weighted_payoff_share",
        ):
            row[f"mean_{col}"] = group[col].mean()
        summaries.append(row)
    return pd.DataFrame(summaries)


def validate_results(results, summary, importance):
    """Numerical/structural checks, separate from statistical CI diagnostics."""
    records = []

    def check(name, condition):
        records.append({
            "validation_check": name,
            "validation_status": "PASS" if bool(condition) else "FAIL",
        })

    plain = results[results["method"].eq("plain")]
    av = results[results["method"].eq("antithetic")]
    cv = results[results["method"].eq("control_variate")]
    direct = results[results["experiment"].eq("rare_event_direct")]
    key = ["experiment", "contract_id", "method", "shift", "n_paths", "random_seed"]
    n_experiments = len(BUDGETS) * len(VALIDATION_SEEDS)
    check("experiment_record_count", len(results) == 21 * n_experiments)
    check("summary_record_count", len(summary) == 21 * len(BUDGETS))
    check("importance_sensitivity_count", len(importance) == len(SHIFTS) * len(BUDGETS))
    check("unique_experiment_keys", not results.duplicated(key).any())
    check("complete_seed_grid", summary["n_seeds"].eq(len(VALIDATION_SEEDS)).all())
    check("finite_prices_and_standard_errors", np.isfinite(
        results[["option_price", "standard_error", "runtime_seconds"]].to_numpy()
    ).all())
    check("nonnegative_standard_errors", results["standard_error"].ge(0).all())
    check("positive_runtime", results["runtime_seconds"].gt(0).all())
    check("nonnegative_raw_mc_prices", results.loc[
        ~results["method"].eq("control_variate"), "option_price"
    ].ge(0).all())
    check("plain_independent_unit_count", plain["n_independent_units"].eq(plain["n_paths"]).all())
    check("antithetic_independent_pair_count", (2 * av["n_independent_units"]).eq(av["n_paths"]).all())
    check("control_budget_reconciliation", (
        cv["pilot_paths"] + cv["n_pricing_paths"]
    ).eq(cv["n_paths"]).all() and cv["n_independent_units"].eq(cv["n_pricing_paths"]).all())
    check("importance_independent_unit_count", direct["n_independent_units"].eq(direct["n_paths"]).all())
    check("standard_error_identity", np.allclose(
        results["standard_error"],
        results["estimator_unit_std"] / np.sqrt(results["n_independent_units"]),
        rtol=1e-10, atol=1e-12,
    ))
    check("confidence_interval_width", np.allclose(
        results["ci_upper"] - results["ci_lower"],
        2 * CRITICAL_Z * results["standard_error"],
    ))
    check("confidence_interval_center", np.allclose(
        0.5 * (results["ci_upper"] + results["ci_lower"]),
        results["option_price"],
    ))
    check("raw_payoff_counts", (
        results["n_positive_payoffs"].ge(0)
        & results["n_positive_payoffs"].le(results["payoff_observations"])
    ).all())
    check("baseline_reconciliation", np.allclose(
        plain.loc[plain["baseline_se"] > 0, "variance_reduction_ratio"], 1.0,
    ) and results["baseline_se"].notna().all())
    check("arithmetic_benchmark_not_fabricated", results.loc[
        results["contract_id"].str.startswith("arithmetic"), "analytical_price"
    ].isna().all())

    x = np.array([0., 2., 4.])
    y = np.array([1., 2., 5.])
    check("zero_beta_identity", np.array_equal(apply_control(x, y, 2., 0.), x))
    check("control_fit_identity", np.isclose(fit_control_beta(3 * y + 1, y), 3.0))

    zero = direct[direct["shift"].eq(0)]
    check("zero_shift_weight_identity", np.allclose(zero["mean_likelihood_weight"], 1))
    check("zero_shift_weight_ess", np.allclose(zero["likelihood_weight_ess"], zero["n_paths"]))
    check("importance_payoff_ess_bounds", (
        direct["weighted_payoff_ess"].ge(0)
        & direct["weighted_payoff_ess"].le(direct["n_positive_payoffs"] + 1e-8)
    ).all())

    # Independent check of the log-geometric law against the existing benchmark.
    mu, variance = geometric_log_moments(RARE_SPOT)
    sd = np.sqrt(variance)
    d2 = (mu - np.log(K)) / sd
    analytical = DISCOUNT * (
        np.exp(mu + variance / 2) * norm.cdf(d2 + sd) - K * norm.cdf(d2)
    )
    check("direct_geometric_analytical_reconciliation", np.isclose(
        analytical, analytical_benchmark(RARE_CONTRACT), rtol=1e-9, atol=1e-12,
    ))
    return pd.DataFrame(records)


def main():
    print("=" * 76)
    print("MONTE CARLO VARIANCE REDUCTION EXPERIMENTS")
    print("=" * 76)
    print(f"Path budgets: {list(BUDGETS)}")
    print(f"Random seeds: {list(VALIDATION_SEEDS)}")
    print(f"Control pilot allocation: {PILOT_FRACTION:.0%}")
    print(f"Importance sampling shifts: {list(SHIFTS)}")

    start = perf_counter()
    rows = []
    for n in BUDGETS:
        for seed in VALIDATION_SEEDS:
            print(f"Running {n:>7,} paths | seed {seed}...", flush=True)
            rows.extend(path_experiment(n, seed))
            rows.extend(importance_experiment(n, seed))

    results = add_efficiency_metrics(pd.DataFrame(rows))
    summary = summarize(results)
    importance = summary[summary["experiment"].eq("rare_event_direct")].copy()
    validation = validate_results(results, summary, importance)

    print(f"\nA. VARIANCE REDUCTION AT {max(BUDGETS):,} PATHS")
    cols = [
        "contract_id", "method", "mean_option_price",
        "mean_standard_error", "se_reduction_pct", "variance_reduction_ratio",
    ]
    print(summary.loc[
        summary["experiment"].eq("path_based") & summary["n_paths"].eq(max(BUDGETS)),
        cols,
    ].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nB. RARE-EVENT IMPORTANCE SAMPLING")
    cols = [
        "shift", "mean_option_price", "empirical_rmse",
        "mean_standard_error", "variance_reduction_ratio",
        "mean_proposal_exercise_probability", "mean_weighted_payoff_ess",
    ]
    print(importance.loc[
        importance["n_paths"].eq(max(BUDGETS)), cols,
    ].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\nC. STATISTICAL PRICING DIAGNOSTICS")
    print(results.groupby(["method", "validation_status"]).size().unstack(fill_value=0))

    print("\nD. STRUCTURAL AND NUMERICAL VALIDATION")
    print(validation.to_string(index=False))
    passed = validation["validation_status"].eq("PASS").all()
    print(f"\nFINAL STATUS: {'PASS' if passed else 'FAIL'} (numerical/structural)")
    print("Statistical REVIEW and DEGENERATE rows require separate interpretation.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "variance_reduction_results.csv": results,
        "variance_reduction_summary.csv": summary,
        "variance_reduction_validation.csv": validation,
        "importance_sampling_sensitivity.csv": importance,
    }
    print("\nE. RESEARCH OUTPUTS")
    for filename, frame in outputs.items():
        frame.to_csv(RESULTS_DIR / filename, index=False)
        print(f"Saved: {filename} | Shape: {frame.shape}")
    print(f"\nTotal execution time: {perf_counter() - start:.3f}s")
    if not passed:
        raise RuntimeError("Structural or numerical validation failed.")


if __name__ == "__main__":
    main()
