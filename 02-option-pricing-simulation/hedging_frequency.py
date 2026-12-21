"""Task 4.2: compare discrete delta hedging frequencies at zero cost.

One short European call, zero dividends; shared paths within each measure.
Physical measure (P) estimates hedging risk; Q supplies mean-zero diagnostics.
Run from 02-option-pricing-simulation: python hedging_frequency.py
"""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import (
    S0, K, T, RISK_FREE_RATE, VOLATILITY, DIVIDEND_YIELD,
    PHYSICAL_DRIFT, N_PATHS, N_STEPS, RANDOM_SEED,
    CONFIDENCE_LEVEL, RESULTS_DIR,
)
from gbm_simulation import simulate_gbm_paths
from delta_hedging import (
    ATOL, pnl_statistics, simulate_delta_hedge, select_tracked_paths,
    bs_delta,
)

# Ordered from no hedge / lowest to highest rebalancing frequency.
FREQUENCIES = (
    ("static", N_STEPS),
    ("monthly", 21),
    ("biweekly", 10),
    ("weekly", 5),
    ("daily", 1),
)
STRATEGIES = ("unhedged",) + tuple(name for name, _ in FREQUENCIES)


def compare_frequencies(measure, drift, time_grid, paths):
    """Return pathwise results, summary, representative paths and checks.

    Reuse the same input price matrix for each strategy. The wide CSV
    stores one row per (measure, path_id), not six copies of the path ID.
    """
    checks, summaries, histories = [], [], []

    def check(strategy, name, condition, residual=np.nan,
              category="NUMERICAL", review=False):
        checks.append({
            "measure": measure, "strategy": strategy,
            "category": category, "validation_check": name,
            "observed_value": residual,
            "validation_status": ("PASS" if condition else
                                  "REVIEW" if review else "FAIL"),
        })

    n_paths = len(paths)
    n_steps = len(time_grid) - 1
    tracked = select_tracked_paths(paths)
    wide = pd.DataFrame({
        "measure": measure,
        "random_seed": RANDOM_SEED,
        "path_id": np.arange(n_paths),
        "terminal_price": paths[:, -1],
        "option_payoff": np.maximum(paths[:, -1] - K, 0.0),
    })
    expected_shape = (N_PATHS, N_STEPS + 1)
    check("all", "shared_price_matrix",
          paths.shape == expected_shape
          and np.isfinite(paths).all()
          and (paths > 0).all()
          and np.allclose(paths[:, 0], S0, rtol=0, atol=ATOL)
          and np.isclose(time_grid[-1], T, rtol=0, atol=ATOL))

    def summarize(strategy, interval, count, premium, pnl, turnover):
        summaries.append({
            "measure": measure, "strategy": strategy,
            "option_type": "call", "position": "short",
            "price_drift": drift, "spot_price": S0, "strike_price": K,
            "maturity_years": T, "risk_free_rate": RISK_FREE_RATE,
            "realized_volatility": VOLATILITY,
            "hedging_volatility": VOLATILITY,
            "transaction_cost_rate": 0.0,
            "n_paths": n_paths, "n_steps": n_steps,
            "random_seed": RANDOM_SEED,
            "rebalance_interval": interval, "n_rebalances": count,
            "initial_premium": premium,
            "confidence_level": CONFIDENCE_LEVEL,
            "mean_rebalancing_turnover": float(np.mean(turnover)),
            "median_rebalancing_turnover": float(np.median(turnover)),
            "p95_rebalancing_turnover": float(np.quantile(turnover, .95)),
            **pnl_statistics(pnl, CONFIDENCE_LEVEL),
        })

    def q_mean_check(strategy, pnl):
        if measure != "Q":
            return
        discounted = np.exp(-RISK_FREE_RATE * T) * np.asarray(pnl)
        se = np.std(discounted, ddof=1) / np.sqrt(n_paths)
        z = float(np.mean(discounted) / se) if se > 0 else np.nan
        critical = norm.ppf((1 + CONFIDENCE_LEVEL) / 2)
        check(strategy, "discounted_pnl_mean_zero",
              np.isfinite(z) and abs(z) <= critical, z,
              category="STATISTICAL", review=True)

    premium = None
    daily_initial = None
    for strategy, interval in FREQUENCIES:
        print(f"  {measure} | {strategy:9s} | interval={interval:3d}", flush=True)
        result, history, diag = simulate_delta_hedge(
            time_grid, paths, K, RISK_FREE_RATE, VOLATILITY,
            option_type="call", rebalance_interval=interval,
            tracked_paths=tracked,
        )
        if premium is None:
            premium = diag["initial_premium"]
            daily_initial = diag["initial_delta"]
            wide["pnl_unhedged"] = result["unhedged_pnl"].to_numpy()
            summarize("unhedged", 0, 0, premium,
                      wide["pnl_unhedged"], np.zeros(n_paths))
            q_mean_check("unhedged", wide["pnl_unhedged"])

        pnl = result["hedged_pnl"].to_numpy()
        turnover = result["rebalancing_turnover"].to_numpy()
        wide[f"pnl_{strategy}"] = pnl
        wide[f"turnover_{strategy}"] = turnover
        summarize(strategy, interval, diag["n_rebalances"],
                  premium, pnl, turnover)
        q_mean_check(strategy, pnl)

        check(strategy, "finite_pnl_and_turnover",
              np.isfinite(pnl).all() and np.isfinite(turnover).all())
        check(strategy, "identical_market_paths",
              np.array_equal(result["path_id"], wide["path_id"])
              and np.array_equal(result["terminal_price"], wide["terminal_price"])
              and np.array_equal(result["option_payoff"], wide["option_payoff"]))
        check(strategy, "same_initial_premium_delta_and_unhedged_pnl",
              abs(diag["initial_premium"] - premium) <= ATOL
              and abs(diag["initial_delta"] - daily_initial) <= ATOL
              and np.allclose(result["unhedged_pnl"], wide["pnl_unhedged"],
                              rtol=0, atol=ATOL))
        check(strategy, "initial_net_value_zero", diag["initial_residual"] <= ATOL,
              diag["initial_residual"])
        check(strategy, "self_financing_rebalance_wealth",
              diag["self_financing_residual"] <= ATOL,
              diag["self_financing_residual"])
        check(strategy, "discounted_trading_gain_identity",
              diag["discounted_gain_residual"] <= ATOL,
              diag["discounted_gain_residual"])
        expected_count = (n_steps - 1) // interval
        check(strategy, "expected_pre_expiry_rebalance_count",
              diag["n_rebalances"] == expected_count, diag["n_rebalances"])
        check(strategy, "nonnegative_rebalancing_turnover",
              np.all(turnover >= 0), float(np.min(turnover)))

        # Independent wealth and static hedge checks.
        explicit = (
            result["terminal_stock_position"] * wide["terminal_price"]
            + result["terminal_cash_balance"] - wide["option_payoff"]
        )
        residual = float(np.max(np.abs(pnl - explicit)))
        check(strategy, "terminal_wealth_identity", residual <= ATOL, residual)
        if strategy == "static":
            static_pnl = (diag["initial_delta"] * wide["terminal_price"]
                          + diag["initial_cash"] * np.exp(RISK_FREE_RATE * T)
                          - wide["option_payoff"])
            residual = float(np.max(np.abs(pnl - static_pnl)))
            check(strategy, "analytical_static_hedge_identity",
                  residual <= ATOL, residual)
            check(strategy, "static_zero_internal_turnover",
                  np.all(turnover == 0), float(np.max(turnover)))

        # Verify the tracked stock positions stay constant between dates
        # and equal Black-Scholes delta on scheduled rebalance dates.
        complete = (len(history) == len(tracked) * (n_steps + 1)
                    and not history.duplicated(
                        ["representative_path", "step"]).any())
        max_position_error = 0.0
        max_turnover_error = 0.0
        for label, idx in tracked.items():
            h = history.loc[history["representative_path"].eq(label)].sort_values("step")
            if len(h) != n_steps + 1:
                complete = False
                continue
            complete &= (np.array_equal(h["step"], np.arange(n_steps + 1))
                         and np.all(h["path_id"] == idx)
                         and np.array_equal(h["spot_price"], paths[idx]))
            position = h["stock_position"].to_numpy()
            scheduled = np.arange(0, n_steps, interval)
            expected = bs_delta(S0, K, T, RISK_FREE_RATE, VOLATILITY)
            target = np.full(n_steps + 1, float(expected))
            # Explicitly carry the last pre-expiry position to maturity.
            for step in scheduled[1:]:
                target[step:] = bs_delta(
                    paths[idx, step], K, T - time_grid[step],
                    RISK_FREE_RATE, VOLATILITY,
                )
            max_position_error = max(max_position_error,
                                     float(np.max(np.abs(position - target))))
            traded = np.sum(np.abs(np.diff(position)) * paths[idx, 1:])
            max_turnover_error = max(max_turnover_error,
                                     abs(float(traded - turnover[idx])))
        check(strategy, "tracked_path_grid_complete", complete)
        check(strategy, "scheduled_delta_and_hold_between_rebalances",
              max_position_error <= ATOL, max_position_error)
        check(strategy, "tracked_dollar_turnover_identity",
              max_turnover_error <= ATOL, max_turnover_error)
        history.insert(0, "measure", measure)
        history.insert(1, "strategy", strategy)
        history.insert(2, "random_seed", RANDOM_SEED)
        histories.append(history)

    summary = pd.DataFrame(summaries)
    base = summary.loc[summary["strategy"].eq("unhedged"), "pnl_std"].iloc[0]
    daily = summary.loc[summary["strategy"].eq("daily"), "pnl_std"].iloc[0]
    summary["std_reduction_pct"] = 100 * (1 - summary["pnl_std"] / base)
    summary["std_ratio_vs_daily"] = summary["pnl_std"] / daily
    check("all", "unique_strategy_summary",
          len(summary) == len(STRATEGIES)
          and set(summary["strategy"]) == set(STRATEGIES)
          and not summary["strategy"].duplicated().any())
    check("all", "finite_summary",
          np.isfinite(summary.select_dtypes(include="number")).all().all())
    return wide, summary, pd.concat(histories, ignore_index=True), pd.DataFrame(checks)


def baseline_reconciliation(results):
    """Compare daily and unhedged P&L to the saved Task 4.1 baseline.

    If the previous CSV is unavailable, record NOT_RUN; if it is present
    but differs, fail instead of silently accepting incompatible paths.
    """
    prior = RESULTS_DIR / "delta_hedging_results.csv"
    row = {"measure": "all", "strategy": "daily",
           "category": "CROSS_FILE", "validation_check": "task_4_1_baseline_reconciliation",
           "observed_value": np.nan, "validation_status": "NOT_RUN"}
    if not prior.exists():
        return pd.DataFrame([row])
    cols = ["measure", "random_seed", "path_id", "terminal_price",
            "option_payoff", "hedged_pnl", "unhedged_pnl", "rebalancing_turnover"]
    old = pd.read_csv(prior, usecols=cols).sort_values(["measure", "path_id"])
    new = results.sort_values(["measure", "path_id"])
    keys = ["measure", "random_seed", "path_id"]
    same_keys = old[keys].reset_index(drop=True).equals(new[keys].reset_index(drop=True))
    residual = np.inf
    if same_keys:
        pairs = [("terminal_price", "terminal_price"),
                 ("option_payoff", "option_payoff"),
                 ("hedged_pnl", "pnl_daily"),
                 ("unhedged_pnl", "pnl_unhedged"),
                 ("rebalancing_turnover", "turnover_daily")]
        residual = max(float(np.max(np.abs(old[a].to_numpy() - new[b].to_numpy())))
                       for a, b in pairs)
    row.update(observed_value=residual,
               validation_status="PASS" if same_keys and residual <= ATOL else "FAIL")
    return pd.DataFrame([row])


def main():
    if DIVIDEND_YIELD != 0:
        raise ValueError("Existing hedge engine assumes zero dividends.")
    if N_STEPS != 252:
        raise ValueError("This experiment uses a 252-step trading-year grid.")
    started = perf_counter()
    print("=" * 76)
    print("DELTA HEDGING — REBALANCING FREQUENCY ANALYSIS")
    print("=" * 76)
    print(f"Paths per measure: {N_PATHS:,} | Trading steps: {N_STEPS} | Seed: {RANDOM_SEED}")
    print(f"Spot: {S0:.2f} | Strike: {K:.2f} | Maturity: {T:.2f} years")
    print(f"Volatility: {VOLATILITY:.2%} | Transaction costs: 0%")
    print("Common random numbers within each probability measure.")

    raw_frames, summaries, histories, validations = [], [], [], []
    for measure, drift in (("P", PHYSICAL_DRIFT), ("Q", RISK_FREE_RATE)):
        print(f"\nGenerating shared {measure} paths | drift {drift:.2%}", flush=True)
        grid, paths = simulate_gbm_paths(
            S0, T, drift, VOLATILITY, N_PATHS, N_STEPS, seed=RANDOM_SEED)
        raw, summary, history, validation = compare_frequencies(measure, drift, grid, paths)
        raw_frames.append(raw)
        summaries.append(summary)
        histories.append(history)
        validations.append(validation)
        del paths

    results = pd.concat(raw_frames, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    history = pd.concat(histories, ignore_index=True)
    validation = pd.concat(validations + [baseline_reconciliation(results)], ignore_index=True)
    print("\nA. HEDGING RISK UNDER PHYSICAL MEASURE (P)")
    cols = ["strategy", "n_rebalances", "mean_pnl", "pnl_std", "rmse_to_zero",
            "loss_var", "loss_es", "std_reduction_pct", "mean_rebalancing_turnover"]
    print(summary.loc[summary["measure"].eq("P"), cols].to_string(
        index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nB. RISK-NEUTRAL (Q) HEDGING DIAGNOSTICS")
    print(summary.loc[summary["measure"].eq("Q"),
                      ["strategy", "mean_pnl", "pnl_std", "mean_ci_lower", "mean_ci_upper"]]
          .to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nC. VALIDATION STATUS")
    print(pd.crosstab(validation["category"], validation["validation_status"]).to_string())
    print("\nTask 4.1 reconciliation:")
    print(validation.loc[validation["category"].eq("CROSS_FILE"),
                         ["validation_check", "observed_value", "validation_status"]]
          .to_string(index=False))
    if validation["validation_status"].eq("REVIEW").any():
        print("\nStatistical REVIEW items (not numerical failures):")
        print(validation.loc[validation["validation_status"].eq("REVIEW"),
                             ["measure", "strategy", "validation_check", "observed_value"]]
              .to_string(index=False))
    failed = validation["validation_status"].eq("FAIL")
    if failed.any():
        print(validation.loc[failed].to_string(index=False))
        raise RuntimeError("Frequency validation failed; new research outputs not exported.")

    print("\nD. RESEARCH OUTPUTS")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "hedging_frequency_results.csv": results,
        "hedging_frequency_summary.csv": summary,
        "hedging_frequency_paths.csv": history,
        "hedging_frequency_validation.csv": validation,
    }
    for name, frame in outputs.items():
        path = RESULTS_DIR / name
        frame.to_csv(path, index=False)
        print(f"Saved: {name} | Shape: {frame.shape} | {path.stat().st_size / 1e6:.2f} MB")
    print("\nFINAL NUMERICAL STATUS: PASS")
    print("Statistical Q-mean tests are diagnostic; no monotonic risk ordering is imposed.")
    print("Turnover is absolute traded dollar notional, excluding opening and expiry.")
    print(f"Total execution time: {perf_counter() - started:.3f}s")


if __name__ == "__main__":
    main()
