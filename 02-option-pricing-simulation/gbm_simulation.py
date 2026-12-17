
"""
Project 02: Option Pricing & Hedging Risk Simulation

Geometric Brownian Motion (GBM) simulation engine.

Supports risk-neutral option valuation and physical-measure
hedging risk analysis using exact GBM discretization.
"""

import numpy as np
import pandas as pd

from config import (
    S0,
    T,
    RISK_FREE_RATE,
    VOLATILITY,
    DIVIDEND_YIELD,
    PHYSICAL_DRIFT,
    N_PATHS,
    N_STEPS,
    RANDOM_SEED,
    RESULTS_DIR,
)


# --------------------------------------------------
# 1. GBM simulation engine
# --------------------------------------------------

def simulate_gbm_paths(
    S0,
    T,
    drift,
    sigma,
    n_paths,
    n_steps,
    seed=None,
):
    """
    Simulate asset price paths using exact GBM discretization.

    Parameters
    ----------
    S0 : float
        Initial asset price.
    T : float
        Simulation horizon in years.
    drift : float
        Annualized price drift.
    sigma : float
        Annualized volatility.
    n_paths : int
        Number of simulation paths.
    n_steps : int
        Number of time steps.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    time_grid : ndarray
        Simulation time grid, shape (n_steps + 1,).
    paths : ndarray
        Simulated asset prices,
        shape (n_paths, n_steps + 1).
    """

    if S0 <= 0:
        raise ValueError("Initial price must be positive.")

    if T <= 0:
        raise ValueError("Time horizon must be positive.")

    if sigma < 0:
        raise ValueError("Volatility cannot be negative.")

    if n_paths <= 0 or n_steps <= 0:
        raise ValueError(
            "Number of paths and steps must be positive."
        )

    dt = T / n_steps

    rng = np.random.default_rng(seed)

    # Standard normal random shocks
    shocks = rng.standard_normal(
        size=(n_paths, n_steps)
    )

    # Exact GBM log-return increments
    log_increments = (
        (drift - 0.5 * sigma**2) * dt
        + sigma * np.sqrt(dt) * shocks
    )

    # Cumulative log returns
    cumulative_log_returns = np.cumsum(
        log_increments,
        axis=1,
    )

    # Initialize price matrix
    paths = np.empty(
        (n_paths, n_steps + 1),
        dtype=np.float64,
    )

    # Initial asset price
    paths[:, 0] = S0

    # Simulated future asset prices
    paths[:, 1:] = (
        S0 * np.exp(cumulative_log_returns)
    )

    time_grid = np.linspace(
        0.0,
        T,
        n_steps + 1,
    )

    return time_grid, paths


# --------------------------------------------------
# 2. Theoretical GBM statistics
# --------------------------------------------------

def gbm_theoretical_statistics(
    S0,
    T,
    drift,
    sigma,
):
    """Calculate theoretical GBM terminal statistics."""

    mean_price = S0 * np.exp(drift * T)

    variance_price = (
        S0**2
        * np.exp(2 * drift * T)
        * np.expm1(sigma**2 * T)
    )

    std_price = np.sqrt(variance_price)

    median_price = S0 * np.exp(
        (drift - 0.5 * sigma**2) * T
    )

    mean_log_return = (
        drift - 0.5 * sigma**2
    ) * T

    std_log_return = sigma * np.sqrt(T)

    return {
        "mean_price": mean_price,
        "median_price": median_price,
        "variance_price": variance_price,
        "std_price": std_price,
        "mean_log_return": mean_log_return,
        "std_log_return": std_log_return,
    }


# --------------------------------------------------
# 3. Simulation summary statistics
# --------------------------------------------------

def summarize_simulation(paths):
    """Summarize the simulated terminal price distribution."""

    initial_price = paths[:, 0]
    terminal_prices = paths[:, -1]

    log_returns = np.log(
        terminal_prices / initial_price
    )

    return {
        "n_paths": paths.shape[0],
        "n_steps": paths.shape[1] - 1,

        "mean_price": np.mean(terminal_prices),
        "median_price": np.median(terminal_prices),

        "variance_price": np.var(
            terminal_prices,
            ddof=1,
        ),

        "std_price": np.std(
            terminal_prices,
            ddof=1,
        ),

        "min_price": np.min(terminal_prices),
        "max_price": np.max(terminal_prices),

        "p01": np.percentile(terminal_prices, 1),
        "p05": np.percentile(terminal_prices, 5),
        "p25": np.percentile(terminal_prices, 25),
        "p75": np.percentile(terminal_prices, 75),
        "p95": np.percentile(terminal_prices, 95),
        "p99": np.percentile(terminal_prices, 99),

        "mean_log_return": np.mean(log_returns),

        "std_log_return": np.std(
            log_returns,
            ddof=1,
        ),

        "probability_of_loss": np.mean(
            terminal_prices < initial_price
        ),
    }


# --------------------------------------------------
# 4. Statistical validation
# --------------------------------------------------

def validate_simulation(
    paths,
    theoretical,
    measure,
):
    """
    Compare simulated statistics with theoretical GBM values.

    Validation uses standardized sampling errors.
    A three-standard-error threshold is used as
    an initial statistical diagnostic.
    """

    terminal_prices = paths[:, -1]

    log_returns = np.log(
        terminal_prices / paths[:, 0]
    )

    n_paths = len(terminal_prices)

    simulated = summarize_simulation(paths)

    # Standard error of the sample mean price
    mean_price_se = (
        theoretical["std_price"]
        / np.sqrt(n_paths)
    )

    # Standard error of the sample mean log return
    mean_log_return_se = (
        theoretical["std_log_return"]
        / np.sqrt(n_paths)
    )

    # Approximate standard error of the sample
    # standard deviation for normal log returns
    std_log_return_se = (
        theoretical["std_log_return"]
        / np.sqrt(2 * (n_paths - 1))
    )

    # Approximate standard error of the sample
    # variance for a lognormal price distribution
    if theoretical["mean_price"] > 0:

        log_variance = np.log1p(
            theoretical["variance_price"]
            / theoretical["mean_price"]**2
        )

        excess_kurtosis = (
            np.exp(4 * log_variance)
            + 2 * np.exp(3 * log_variance)
            + 3 * np.exp(2 * log_variance)
            - 6
        )

        variance_price_se = (
            theoretical["variance_price"]
            * np.sqrt(
                (excess_kurtosis + 2) / n_paths
            )
        )

    else:
        variance_price_se = 0.0

    metrics = {
        "mean_price": mean_price_se,
        "variance_price": variance_price_se,
        "mean_log_return": mean_log_return_se,
        "std_log_return": std_log_return_se,
    }

    rows = []

    for metric, standard_error in metrics.items():

        theoretical_value = theoretical[metric]
        simulated_value = simulated[metric]

        absolute_error = abs(
            simulated_value - theoretical_value
        )

        if standard_error > 0:

            z_score = (
                simulated_value - theoretical_value
            ) / standard_error

            status = (
                "PASS"
                if abs(z_score) <= 3.0
                else "REVIEW"
            )

        else:

            z_score = np.nan

            status = (
                "PASS"
                if np.isclose(
                    simulated_value,
                    theoretical_value,
                    atol=1e-10,
                    rtol=0,
                )
                else "REVIEW"
            )

        rows.append({
            "measure": measure,
            "metric": metric,
            "theoretical_value": theoretical_value,
            "simulated_value": simulated_value,
            "absolute_error": absolute_error,
            "standard_error": standard_error,
            "z_score": z_score,
            "validation_status": status,
        })

    # Structural validation
    structural_checks = {
        "initial_price_consistency": np.allclose(
            paths[:, 0],
            paths[0, 0],
            rtol=0,
            atol=1e-10,
        ),

        "positive_asset_prices": np.all(
            paths > 0
        ),

        "finite_asset_prices": np.all(
            np.isfinite(paths)
        ),
    }

    for metric, passed in structural_checks.items():

        rows.append({
            "measure": measure,
            "metric": metric,
            "theoretical_value": 1.0,
            "simulated_value": float(passed),
            "absolute_error": float(not passed),
            "standard_error": np.nan,
            "z_score": np.nan,
            "validation_status": (
                "PASS" if passed else "FAIL"
            ),
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 5. Baseline simulation
# --------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("GEOMETRIC BROWNIAN MOTION SIMULATION")
    print("=" * 65)

    print("\nBaseline Parameters")
    print("-" * 65)

    print(f"Initial Spot Price:      ${S0:,.2f}")
    print(f"Time Horizon:             {T:.2f} years")
    print(f"Annualized Volatility:    {VOLATILITY:.2%}")
    print(f"Simulation Paths:         {N_PATHS:,}")
    print(f"Trading Steps:            {N_STEPS:,}")
    print(f"Random Seed:              {RANDOM_SEED}")

    # Annualized price drift under each measure
    measures = {
        "Risk-neutral (Q)": (
            RISK_FREE_RATE - DIVIDEND_YIELD
        ),
        "Physical (P)": (
            PHYSICAL_DRIFT - DIVIDEND_YIELD
        ),
    }

    summary_rows = []
    validation_frames = []

    for measure, drift in measures.items():

        print("\n" + "=" * 65)
        print(measure.upper())
        print("=" * 65)

        time_grid, paths = simulate_gbm_paths(
            S0=S0,
            T=T,
            drift=drift,
            sigma=VOLATILITY,
            n_paths=N_PATHS,
            n_steps=N_STEPS,
            seed=RANDOM_SEED,
        )

        theoretical = gbm_theoretical_statistics(
            S0=S0,
            T=T,
            drift=drift,
            sigma=VOLATILITY,
        )

        simulated = summarize_simulation(paths)

        validation = validate_simulation(
            paths=paths,
            theoretical=theoretical,
            measure=measure,
        )

        print(f"\nAnnualized Price Drift:   {drift:.2%}")
        print(f"Price Matrix Shape:       {paths.shape}")

        print("\nTerminal Price Statistics")
        print("-" * 65)

        print(
            f"{'Metric':<25}"
            f"{'Theoretical':>18}"
            f"{'Simulated':>18}"
        )

        print("-" * 65)

        for metric in [
            "mean_price",
            "median_price",
            "std_price",
            "variance_price",
            "mean_log_return",
            "std_log_return",
        ]:

            print(
                f"{metric:<25}"
                f"{theoretical[metric]:>18.6f}"
                f"{simulated[metric]:>18.6f}"
            )

        print("\nTerminal Price Percentiles")
        print("-" * 65)

        print(f"1st Percentile:          ${simulated['p01']:.4f}")
        print(f"5th Percentile:          ${simulated['p05']:.4f}")
        print(f"Median:                  ${simulated['median_price']:.4f}")
        print(f"95th Percentile:         ${simulated['p95']:.4f}")
        print(f"99th Percentile:         ${simulated['p99']:.4f}")

        print(
            "Probability of Loss:      "
            f"{simulated['probability_of_loss']:.2%}"
        )

        print("\nModel Validation")
        print("-" * 65)

        print(
            validation[
                [
                    "metric",
                    "z_score",
                    "validation_status",
                ]
            ].to_string(index=False)
        )

        summary_rows.append({
            "measure": measure,
            "initial_price": S0,
            "horizon_years": T,
            "annualized_drift": drift,
            "annualized_volatility": VOLATILITY,
            "random_seed": RANDOM_SEED,
            **simulated,
        })

        validation_frames.append(validation)

        # Release the price matrix before the next simulation
        del paths

    # --------------------------------------------------
    # Export results
    # --------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_df = pd.DataFrame(summary_rows)

    validation_df = pd.concat(
        validation_frames,
        ignore_index=True,
    )

    summary_path = (
        RESULTS_DIR / "gbm_simulation_summary.csv"
    )

    validation_path = (
        RESULTS_DIR / "gbm_validation.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        float_format="%.10f",
    )

    validation_df.to_csv(
        validation_path,
        index=False,
        float_format="%.10f",
    )

    print("\n" + "=" * 65)
    print("SIMULATION COMPLETED")
    print("=" * 65)

    print(f"\nSummary saved to: {summary_path}")
    print(f"Validation saved to: {validation_path}")


if __name__ == "__main__":
    main()
