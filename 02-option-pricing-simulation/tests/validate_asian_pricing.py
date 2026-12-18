
"""
Supplementary validation for Asian option pricing.

Validates controlled examples, custom monitoring,
analytical boundary cases, invalid inputs,
and exported research results.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

from config import (
    S0,
    K,
    T,
    RISK_FREE_RATE,
    VOLATILITY,
    DIVIDEND_YIELD,
    RANDOM_SEED,
    N_PATHS,
    N_STEPS,
    RESULTS_DIR,
)

from asian_option_pricing import (
    calculate_average_prices,
    calculate_asian_payoff,
    geometric_asian_price,
    price_asian_option_mc,
)

from black_scholes import black_scholes_price


def main():

    print("=" * 70)
    print("SUPPLEMENTARY ASIAN PRICING VALIDATION")
    print("=" * 70)

    # ==================================================
    # 1. Controlled numerical examples
    # ==================================================

    paths = np.array([
        [100, 90, 100, 110],
        [100, 80, 90, 100],
        [100, 110, 120, 130],
    ], dtype=float)

    arithmetic = calculate_average_prices(
        paths,
        averaging_method="arithmetic",
    )

    geometric = calculate_average_prices(
        paths,
        averaging_method="geometric",
    )

    np.testing.assert_allclose(
        arithmetic,
        [100, 90, 120],
    )

    expected_geometric = np.array([
        (90 * 100 * 110) ** (1 / 3),
        (80 * 90 * 100) ** (1 / 3),
        (110 * 120 * 130) ** (1 / 3),
    ])

    np.testing.assert_allclose(
        geometric,
        expected_geometric,
    )

    np.testing.assert_allclose(
        calculate_asian_payoff(
            arithmetic, 100, "call"
        ),
        [0, 0, 20],
    )

    np.testing.assert_allclose(
        calculate_asian_payoff(
            arithmetic, 100, "put"
        ),
        [0, 10, 0],
    )

    print("\nControlled Numerical Examples - PASS")

    # ==================================================
    # 2. Custom monitoring schedule
    # ==================================================

    custom_arithmetic = calculate_average_prices(
        paths,
        averaging_method="arithmetic",
        monitoring_indices=[1, 3],
    )

    custom_geometric = calculate_average_prices(
        paths,
        averaging_method="geometric",
        monitoring_indices=[1, 3],
    )

    np.testing.assert_allclose(
        custom_arithmetic,
        [100, 90, 120],
    )

    np.testing.assert_allclose(
        custom_geometric,
        np.sqrt(paths[:, 1] * paths[:, 3]),
    )

    include_initial = calculate_average_prices(
        paths,
        averaging_method="arithmetic",
        monitoring_indices=[0, 1, 2, 3],
    )

    np.testing.assert_allclose(
        include_initial,
        [100, 92.5, 115],
    )

    print("Custom Monitoring Schedule - PASS")

    # ==================================================
    # 3. Analytical monitoring consistency
    # ==================================================

    times = np.linspace(
        T / N_STEPS,
        T,
        N_STEPS,
    )

    for option_type in ("call", "put"):

        regular_price = geometric_asian_price(
            S=S0,
            K=K,
            T=T,
            r=RISK_FREE_RATE,
            sigma=VOLATILITY,
            q=DIVIDEND_YIELD,
            n_observations=N_STEPS,
            option_type=option_type,
        )

        custom_price = geometric_asian_price(
            S=S0,
            K=K,
            T=T,
            r=RISK_FREE_RATE,
            sigma=VOLATILITY,
            q=DIVIDEND_YIELD,
            monitoring_times=times,
            option_type=option_type,
        )

        np.testing.assert_allclose(
            regular_price,
            custom_price,
            atol=1e-10,
            rtol=0,
        )

        # Independent covariance-matrix calculation
        # for an irregular observation schedule.

        irregular_times = T * np.array([
            0.10, 0.35, 0.70, 1.00
        ])

        covariance = np.minimum.outer(
            irregular_times,
            irregular_times,
        )

        log_variance = (
            VOLATILITY**2 * covariance.mean()
        )

        log_mean = (
            np.log(S0)
            + (
                RISK_FREE_RATE
                - DIVIDEND_YIELD
                - 0.5 * VOLATILITY**2
            ) * irregular_times.mean()
        )

        from scipy.stats import norm

        log_std = np.sqrt(log_variance)

        expected_average = np.exp(
            log_mean + 0.5 * log_variance
        )

        d1 = (
            log_mean - np.log(K) + log_variance
        ) / log_std

        d2 = d1 - log_std

        if option_type == "call":
            expected_price = (
                expected_average * norm.cdf(d1)
                - K * norm.cdf(d2)
            )
        else:
            expected_price = (
                K * norm.cdf(-d2)
                - expected_average * norm.cdf(-d1)
            )

        expected_price *= np.exp(
            -RISK_FREE_RATE * T
        )

        irregular_price = geometric_asian_price(
            S=S0,
            K=K,
            T=T,
            r=RISK_FREE_RATE,
            sigma=VOLATILITY,
            q=DIVIDEND_YIELD,
            monitoring_times=irregular_times,
            option_type=option_type,
        )

        np.testing.assert_allclose(
            irregular_price,
            expected_price,
            atol=1e-10,
            rtol=0,
        )

    print("Analytical Monitoring Consistency - PASS")

    # ==================================================
    # 4. Deterministic zero-volatility boundary
    # ==================================================

    deterministic_average = S0 * np.exp(
        (RISK_FREE_RATE - DIVIDEND_YIELD)
        * times.mean()
    )

    for option_type in ("call", "put"):

        expected_payoff = (
            max(deterministic_average - K, 0)
            if option_type == "call"
            else max(K - deterministic_average, 0)
        )

        expected_price = (
            np.exp(-RISK_FREE_RATE * T)
            * expected_payoff
        )

        analytical_price = geometric_asian_price(
            S=S0,
            K=K,
            T=T,
            r=RISK_FREE_RATE,
            sigma=0.0,
            q=DIVIDEND_YIELD,
            n_observations=N_STEPS,
            option_type=option_type,
        )

        np.testing.assert_allclose(
            analytical_price,
            expected_price,
            atol=1e-10,
            rtol=0,
        )

    print("Zero-volatility Boundary - PASS")

    # ==================================================
    # 5. Invalid input validation
    # ==================================================

    invalid_cases = [
        (
            "Invalid averaging method",
            lambda: calculate_average_prices(
                paths, "invalid"
            ),
        ),
        (
            "One-dimensional paths",
            lambda: calculate_average_prices(
                [100, 110]
            ),
        ),
        (
            "Non-positive prices",
            lambda: calculate_average_prices(
                [[100, 0, 110]]
            ),
        ),
        (
            "Non-finite prices",
            lambda: calculate_average_prices(
                [[100, np.nan, 110]]
            ),
        ),
        (
            "Empty monitoring schedule",
            lambda: calculate_average_prices(
                paths, monitoring_indices=[]
            ),
        ),
        (
            "Duplicate monitoring indices",
            lambda: calculate_average_prices(
                paths, monitoring_indices=[1, 1]
            ),
        ),
        (
            "Out-of-range monitoring index",
            lambda: calculate_average_prices(
                paths, monitoring_indices=[4]
            ),
        ),
        (
            "Non-integer monitoring index",
            lambda: calculate_average_prices(
                paths, monitoring_indices=[1.5]
            ),
        ),
        (
            "Negative volatility",
            lambda: geometric_asian_price(
                S0, K, T, RISK_FREE_RATE, -0.2
            ),
        ),
        (
            "Invalid observation time",
            lambda: geometric_asian_price(
                S0, K, T,
                RISK_FREE_RATE, VOLATILITY,
                monitoring_times=[0.5 * T, 1.5 * T],
            ),
        ),
        (
            "Invalid option type",
            lambda: calculate_asian_payoff(
                arithmetic, K, "invalid"
            ),
        ),
        (
            "Invalid strike",
            lambda: calculate_asian_payoff(
                arithmetic, -100, "call"
            ),
        ),
    ]

    print("\nInvalid Input Validation")

    for name, operation in invalid_cases:

        try:
            operation()

        except ValueError:
            print(f"  {name}: PASS")

        else:
            raise AssertionError(
                f"{name}: Expected ValueError."
            )

    # ==================================================
    # 6. CSV export integrity
    # ==================================================

    print("\n" + "=" * 70)
    print("CSV EXPORT INTEGRITY CHECK")
    print("=" * 70)

    pricing = pd.read_csv(
        RESULTS_DIR / "asian_option_pricing.csv"
    )

    validation = pd.read_csv(
        RESULTS_DIR / "asian_pricing_validation.csv"
    )

    comparison = pd.read_csv(
        RESULTS_DIR / "asian_averaging_comparison.csv"
    )

    european = pd.read_csv(
        RESULTS_DIR / "european_option_pricing.csv"
    )

    for name, df, expected_rows in [
        ("Pricing", pricing, 4),
        ("Validation", validation, 19),
        ("Comparison", comparison, 6),
    ]:

        assert len(df) == expected_rows
        assert df.columns.is_unique
        assert df["random_seed"].eq(RANDOM_SEED).all()
        assert df["n_paths"].eq(N_PATHS).all()

        print(f"{name}: {df.shape} - PASS")

    assert validation[
        "validation_status"
    ].eq("PASS").all()

    assert not pricing.duplicated(
        ["averaging_method", "option_type"]
    ).any()

    assert not comparison.duplicated(
        ["product_type", "option_type"]
    ).any()

    assert set(pricing["averaging_method"]) == {
        "arithmetic", "geometric"
    }

    assert set(comparison["product_type"]) == {
        "european", "arithmetic", "geometric"
    }

    assert set(pricing["option_type"]) == {
        "call", "put"
    }

    assert set(comparison["option_type"]) == {
        "call", "put"
    }

    for df in (pricing, comparison):

        assert df["option_price"].ge(0).all()
        assert df["standard_error"].ge(0).all()

        assert df["exercise_probability"].between(
            0, 1
        ).all()

        assert (
            df["ci_lower"] <= df["option_price"]
        ).all()

        assert (
            df["ci_upper"] >= df["option_price"]
        ).all()

        np.testing.assert_allclose(
            df["standard_error"],
            df["discounted_payoff_std"]
            / np.sqrt(df["n_paths"]),
        )

    print("Pricing Statistics Consistency - PASS")

    # Analytical benchmark fields.

    geo = pricing[
        pricing["averaging_method"] == "geometric"
    ]

    arith = pricing[
        pricing["averaging_method"] == "arithmetic"
    ]

    assert geo["analytical_price"].notna().all()

    assert geo[
        "pricing_validation_status"
    ].eq("PASS").all()

    assert arith["analytical_price"].isna().all()

    assert arith[
        "pricing_validation_status"
    ].eq("NOT_APPLICABLE").all()

    print("Analytical Benchmark Fields - PASS")

    # ==================================================
    # 7. Cross-file reconciliation
    # ==================================================

    pricing_index = pricing.set_index(
        ["averaging_method", "option_type"]
    )

    comparison_index = comparison.set_index(
        ["product_type", "option_type"]
    )

    european_index = european.set_index(
        "option_type"
    )

    for method in ("arithmetic", "geometric"):

        for option_type in ("call", "put"):

            key = (method, option_type)

            for metric in [
                "option_price",
                "standard_error",
                "discounted_payoff_std",
                "exercise_probability",
            ]:

                np.testing.assert_allclose(
                    pricing_index.loc[key, metric],
                    comparison_index.loc[key, metric],
                    atol=1e-10,
                    rtol=0,
                )

    print("Asian Cross-file Reconciliation - PASS")

    for option_type in ("call", "put"):

        for metric in [
            "option_price",
            "standard_error",
            "discounted_payoff_std",
        ]:

            np.testing.assert_allclose(
                european_index.loc[
                    option_type, metric
                ],
                comparison_index.loc[
                    ("european", option_type),
                    metric,
                ],
                atol=1e-10,
                rtol=0,
            )

    print("European Pricing Reconciliation - PASS")
    print("Reproducibility Metadata - PASS")

    print("\n" + "=" * 70)
    print("ALL SUPPLEMENTARY VALIDATION CHECKS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()
