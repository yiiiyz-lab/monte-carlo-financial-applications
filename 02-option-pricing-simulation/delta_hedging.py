"""Task 4.1 — self-financing dynamic delta hedging under GBM.

Baseline: one short European call, daily rebalancing, zero costs/dividends.
Physical paths measure realized hedging risk; risk-neutral paths provide a
statistical pricing/hedging diagnostic. The put is an independent parity check.

"""

from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm

from config import (
    S0, K, T, RISK_FREE_RATE, VOLATILITY, DIVIDEND_YIELD, PHYSICAL_DRIFT,
    N_PATHS, N_STEPS, RANDOM_SEED, CONFIDENCE_LEVEL, RESULTS_DIR,
)
from gbm_simulation import simulate_gbm_paths
from black_scholes import black_scholes_price

ATOL = 1e-9
REBALANCE_INTERVAL = 1


def bs_delta(spot, strike, tau, rate, sigma, option_type="call"):
    """Vectorized Black–Scholes delta for zero-dividend shares."""
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be call or put.")
    if tau <= 0 or sigma <= 0 or strike <= 0:
        raise ValueError("Delta requires positive strike, maturity and volatility.")
    spot = np.asarray(spot, dtype=float)
    if not np.isfinite(spot).all() or np.any(spot <= 0):
        raise ValueError("Spot prices must be finite and positive.")
    d1 = (np.log(spot / strike) + (rate + 0.5 * sigma**2) * tau) / (
        sigma * np.sqrt(tau)
    )
    call_delta = ndtr(d1)
    return call_delta if option_type == "call" else call_delta - 1.0


def option_payoff(spot, strike, option_type):
    if option_type == "call":
        return np.maximum(spot - strike, 0.0)
    if option_type == "put":
        return np.maximum(strike - spot, 0.0)
    raise ValueError("option_type must be call or put.")


def bs_mark(spot, strike, tau, rate, sigma, option_type):
    """Vectorized mark for tracked paths; at expiry the mark is the payoff."""
    spot = np.asarray(spot, dtype=float)
    if tau <= 0:
        return option_payoff(spot, strike, option_type)
    d1 = (np.log(spot / strike) + (rate + 0.5 * sigma**2) * tau) / (
        sigma * np.sqrt(tau)
    )
    d2 = d1 - sigma * np.sqrt(tau)
    call = spot * ndtr(d1) - strike * np.exp(-rate * tau) * ndtr(d2)
    if option_type == "call":
        return call
    if option_type == "put":
        return call - spot + strike * np.exp(-rate * tau)
    raise ValueError("option_type must be call or put.")


def select_tracked_paths(paths):
    """Select paths by terminal spot percentile, without using hedging P&L."""
    terminal = paths[:, -1]
    return {
        f"terminal_spot_p{percentile:02d}": int(
            np.argmin(np.abs(terminal - np.percentile(terminal, percentile)))
        )
        for percentile in (5, 50, 95)
    }


def simulate_delta_hedge(
    time_grid, paths, strike, rate, hedging_volatility,
    option_type="call", rebalance_interval=1, tracked_paths=None,
):
    """Hedge one short option on each simulated path.

    The stock position is long-option delta, offsetting a short option.
    Cash earns/pays the risk-free rate. Trades are funded by cash. Dividends
    and transaction costs are excluded. At expiry the stock and cash are
    valued and the option payoff is settled; no last-minute rehedge occurs.

    rebalance_interval is measured in simulation steps (1 = every step).
    hedging_volatility can be different from the volatility used to generate paths.
    """
    t = np.asarray(time_grid, dtype=float)
    s = np.asarray(paths, dtype=float)
    if s.ndim != 2 or s.shape[0] < 2 or s.shape[1] != len(t):
        raise ValueError("Expected a price matrix with at least two complete paths.")
    if t.ndim != 1 or len(t) < 2 or t[0] != 0 or not np.all(np.diff(t) > 0):
        raise ValueError("Time grid must start at zero and be strictly increasing.")
    if not np.isfinite(t).all() or not np.isfinite(s).all() or np.any(s <= 0):
        raise ValueError("Time and positive prices must be finite.")
    if not np.allclose(s[:, 0], s[0, 0], rtol=0, atol=ATOL):
        raise ValueError("All paths must share the same initial spot.")
    if not isinstance(rebalance_interval, (int, np.integer)) or rebalance_interval < 1:
        raise ValueError("Rebalancing interval must be a positive integer.")
    if not np.isfinite([strike, rate, hedging_volatility]).all():
        raise ValueError("Model parameters must be finite.")
    if strike <= 0 or hedging_volatility <= 0:
        raise ValueError("Strike and hedging volatility must be positive.")

    n_paths, columns = s.shape
    n_steps = columns - 1
    maturity = float(t[-1])
    initial_spot = float(s[0, 0])
    premium = float(black_scholes_price(
        initial_spot, strike, maturity, rate, hedging_volatility,
        q=0.0, option_type=option_type,
    ))
    delta0 = float(bs_delta(
        initial_spot, strike, maturity, rate, hedging_volatility, option_type,
    ))
    delta = np.full(n_paths, delta0)
    cash = np.full(n_paths, premium - delta0 * initial_spot)
    initial_residual = float(np.max(np.abs(delta * initial_spot + cash - premium)))
    turnover = np.zeros(n_paths)
    discounted_gain = np.zeros(n_paths)
    max_trade_residual = 0.0
    n_rebalances = 0

    tracked_paths = {} if tracked_paths is None else dict(tracked_paths)
    labels = list(tracked_paths)
    indices = np.array(list(tracked_paths.values()), dtype=int)
    if len(indices) and (np.any(indices < 0) or np.any(indices >= n_paths)):
        raise ValueError("Invalid tracked path index.")
    history = []

    def save_history(step):
        if not len(indices):
            return
        spot = s[indices, step]
        mark = bs_mark(spot, strike, maturity - t[step], rate,
                       hedging_volatility, option_type)
        hedge = delta[indices] * spot + cash[indices]
        for j, label in enumerate(labels):
            history.append({
                "representative_path": label,
                "path_id": int(indices[j]),
                "step": step,
                "time_years": t[step],
                "spot_price": spot[j],
                "stock_position": delta[indices[j]],
                "cash_balance": cash[indices[j]],
                "option_mark": mark[j],
                "hedge_value": hedge[j],
                "net_hedged_pnl": hedge[j] - mark[j],
            })

    save_history(0)
    for step in range(1, n_steps + 1):
        dt = t[step] - t[step - 1]
        spot = s[:, step]

        # Discounted stock trading gain from the position held during this interval.
        discounted_gain += delta * (
            np.exp(-rate * t[step]) * spot
            - np.exp(-rate * t[step - 1]) * s[:, step - 1]
        )
        cash *= np.exp(rate * dt)

        if step < n_steps and step % rebalance_interval == 0:
            wealth_before = delta * spot + cash
            new_delta = bs_delta(
                spot, strike, maturity - t[step], rate, hedging_volatility,
                option_type,
            )
            trade = new_delta - delta
            cash -= trade * spot
            turnover += np.abs(trade) * spot
            delta = new_delta
            wealth_after = delta * spot + cash
            max_trade_residual = max(
                max_trade_residual,
                float(np.max(np.abs(wealth_after - wealth_before))),
            )
            n_rebalances += 1

        # If step == n_steps, the recorded stock position is the one HELD
        # over the final interval, not the theoretical expiry delta.
        save_history(step)

    terminal = s[:, -1]
    payoff = option_payoff(terminal, strike, option_type)
    terminal_stock = delta * terminal
    terminal_hedge = terminal_stock + cash
    hedged_pnl = terminal_hedge - payoff
    unhedged_pnl = premium * np.exp(rate * maturity) - payoff
    discounted_pnl = np.exp(-rate * maturity) * hedged_pnl
    discounted_identity = (
        premium + discounted_gain - np.exp(-rate * maturity) * payoff
    )
    gain_residual = float(np.max(np.abs(discounted_pnl - discounted_identity)))

    frame = pd.DataFrame({
        "path_id": np.arange(n_paths),
        "terminal_price": terminal,
        "option_payoff": payoff,
        "terminal_stock_position": delta,
        "terminal_stock_value": terminal_stock,
        "terminal_cash_balance": cash,
        "terminal_hedge_value": terminal_hedge,
        "hedged_pnl": hedged_pnl,
        "unhedged_pnl": unhedged_pnl,
        "discounted_hedged_pnl": discounted_pnl,
        # Internal rebalancing only; opening and maturity trades excluded.
        "rebalancing_turnover": turnover,
    })
    diagnostics = {
        "initial_premium": premium,
        "initial_delta": delta0,
        "initial_cash": premium - delta0 * initial_spot,
        "n_rebalances": n_rebalances,
        "initial_residual": initial_residual,
        "self_financing_residual": max_trade_residual,
        "discounted_gain_residual": gain_residual,
    }
    return frame, pd.DataFrame(history), diagnostics


def pnl_statistics(pnl, confidence_level=CONFIDENCE_LEVEL):
    """Terminal P&L distribution metrics; positive P&L favors the option seller."""
    pnl = np.asarray(pnl, dtype=float)
    std = float(np.std(pnl, ddof=1))
    mean = float(np.mean(pnl))
    se = std / np.sqrt(len(pnl))
    q = norm.ppf((1 + confidence_level) / 2)
    lower_tail = float(np.quantile(pnl, 1 - confidence_level))
    return {
        "mean_pnl": mean,
        "pnl_std": std,
        "mean_standard_error": se,
        "mean_ci_lower": mean - q * se,
        "mean_ci_upper": mean + q * se,
        "rmse_to_zero": float(np.sqrt(np.mean(pnl**2))),
        "mean_absolute_error": float(np.mean(np.abs(pnl))),
        "p01": float(np.quantile(pnl, 0.01)),
        "p05": float(np.quantile(pnl, 0.05)),
        "p50": float(np.quantile(pnl, 0.50)),
        "p95": float(np.quantile(pnl, 0.95)),
        "p99": float(np.quantile(pnl, 0.99)),
        "probability_of_loss": float(np.mean(pnl < 0)),
        "loss_var": -lower_tail,
        "loss_es": -float(np.mean(pnl[pnl <= lower_tail])),
    }


def validation_records(measure, paths, time_grid, call, put, call_diag, put_diag,
                       history, interval):
    """Numerical identities are separate from sampling-based diagnostics."""
    checks = []

    def check(name, condition, residual=np.nan):
        checks.append({
            "measure": measure,
            "category": "NUMERICAL",
            "validation_check": name,
            "observed_value": residual,
            "validation_status": "PASS" if bool(condition) else "FAIL",
        })

    check("finite_pathwise_prices_and_pnl", np.isfinite(
        call.select_dtypes(include="number").to_numpy()).all()
        and np.isfinite(put.select_dtypes(include="number").to_numpy()).all())
    check("path_and_time_grid_dimensions",
          paths.shape == (N_PATHS, N_STEPS + 1)
          and np.isclose(time_grid[-1], T, rtol=0, atol=ATOL))
    check("expected_initial_spot", np.allclose(paths[:, 0], S0, rtol=0, atol=ATOL))
    initial = max(call_diag["initial_residual"], put_diag["initial_residual"])
    check("initial_net_value_zero", initial <= ATOL, initial)
    residual = max(call_diag["self_financing_residual"], put_diag["self_financing_residual"])
    check("self_financing_rebalance_wealth", residual <= ATOL, residual)
    residual = max(call_diag["discounted_gain_residual"], put_diag["discounted_gain_residual"])
    check("discounted_trading_gain_identity", residual <= ATOL, residual)

    expected_rebalances = (len(time_grid) - 2) // interval
    check("rebalancing_count_excludes_maturity",
          call_diag["n_rebalances"] == expected_rebalances
          and put_diag["n_rebalances"] == expected_rebalances,
          call_diag["n_rebalances"])

    # Independent scalar delta benchmark using a central price difference.
    h = S0 * 1e-4
    fd = (black_scholes_price(S0 + h, K, T, RISK_FREE_RATE, VOLATILITY,
                             q=0.0, option_type="call")
          - black_scholes_price(S0 - h, K, T, RISK_FREE_RATE, VOLATILITY,
                                q=0.0, option_type="call")) / (2 * h)
    delta_error = abs(fd - call_diag["initial_delta"])
    check("initial_delta_finite_difference", delta_error < 1e-6, delta_error)

    residual = abs(call_diag["initial_delta"] - put_diag["initial_delta"] - 1)
    check("initial_call_put_delta_identity", residual <= ATOL, residual)
    residual = float(np.max(np.abs(call["hedged_pnl"] - put["hedged_pnl"])))
    check("pathwise_call_put_hedging_error_identity", residual <= ATOL, residual)

    # A buy-and-hold delta hedge provides a separately calculable limiting case.
    small = paths[:8]
    no_rebalance, _, _ = simulate_delta_hedge(
        time_grid, small, K, RISK_FREE_RATE, VOLATILITY,
        option_type="call", rebalance_interval=len(time_grid) - 1,
    )
    explicit = (
        call_diag["initial_delta"] * small[:, -1]
        + call_diag["initial_cash"] * np.exp(RISK_FREE_RATE * T)
        - option_payoff(small[:, -1], K, "call")
    )
    residual = float(np.max(np.abs(no_rebalance["hedged_pnl"] - explicit)))
    check("static_hedge_limiting_case", residual <= ATOL, residual)

    check("tracked_path_history_complete",
          len(history) == 3 * len(time_grid)
          and not history.duplicated(["representative_path", "step"]).any())
    check("nonnegative_turnover",
          call["rebalancing_turnover"].ge(0).all()
          and put["rebalancing_turnover"].ge(0).all())

    # Under Q, discounted self-financing stock/cash wealth and discounted
    # option payoff have the same expectation. Sampling noise is not a failure.
    if measure == "Q":
        pnl = call["discounted_hedged_pnl"].to_numpy()
        se = np.std(pnl, ddof=1) / np.sqrt(len(pnl))
        z = np.mean(pnl) / se if se > 0 else np.nan
        critical = norm.ppf((1 + CONFIDENCE_LEVEL) / 2)
        status = ("REVIEW" if not np.isfinite(z) else
                  "PASS" if abs(z) <= critical else "REVIEW")
        checks.append({
            "measure": measure,
            "category": "STATISTICAL",
            "validation_check": "discounted_hedging_pnl_mean_zero",
            "observed_value": z,
            "validation_status": status,
        })
    return checks


def main():
    if DIVIDEND_YIELD != 0:
        raise ValueError("Task 4.1 assumes zero dividends; dividend cash flows are not modeled.")
    print("=" * 76)
    print("DYNAMIC DELTA HEDGING — ZERO TRANSACTION COST BASELINE")
    print("=" * 76)
    print(f"Initial spot: {S0:.2f} | Strike: {K:.2f} | Maturity: {T:.2f}")
    print(f"Risk-free rate: {RISK_FREE_RATE:.2%} | Hedge volatility: {VOLATILITY:.2%}")
    print(f"Paths per measure: {N_PATHS:,} | Trading steps: {N_STEPS}")
    print(f"Rebalance interval: {REBALANCE_INTERVAL} step(s) | Seed: {RANDOM_SEED}")

    started = perf_counter()
    distributions, histories, summaries, validations = [], [], [], []
    # Physical drift is distinct from the risk-neutral stock price drift.
    for measure, drift in (("P", PHYSICAL_DRIFT), ("Q", RISK_FREE_RATE)):
        print(f"\nSimulating measure {measure} | annual price drift {drift:.2%}...", flush=True)
        time_grid, paths = simulate_gbm_paths(
            S0, T, drift, VOLATILITY, N_PATHS, N_STEPS, seed=RANDOM_SEED,
        )
        call, history, diag = simulate_delta_hedge(
            time_grid, paths, K, RISK_FREE_RATE, VOLATILITY,
            option_type="call", rebalance_interval=REBALANCE_INTERVAL,
            tracked_paths=select_tracked_paths(paths),
        )
        put, _, put_diag = simulate_delta_hedge(
            time_grid, paths, K, RISK_FREE_RATE, VOLATILITY,
            option_type="put", rebalance_interval=REBALANCE_INTERVAL,
        )
        validations.extend(validation_records(
            measure, paths, time_grid, call, put, diag, put_diag,
            history, REBALANCE_INTERVAL,
        ))

        print(f"Initial call premium: {diag['initial_premium']:.6f}")
        print(f"Initial delta:        {diag['initial_delta']:.6f}")
        print(f"Initial cash:         {diag['initial_cash']:.6f}")
        print(f"Pre-expiry rebalances: {diag['n_rebalances']}")

        for strategy in ("unhedged", "delta_hedged"):
            col = "hedged_pnl" if strategy == "delta_hedged" else "unhedged_pnl"
            row = {
                "measure": measure, "option_type": "call",
                "position": "short", "strategy": strategy,
                "price_drift": drift, "realized_volatility": VOLATILITY,
                "hedging_volatility": VOLATILITY,
                "n_paths": N_PATHS, "n_steps": N_STEPS,
                "random_seed": RANDOM_SEED,
                "rebalance_interval": REBALANCE_INTERVAL if strategy == "delta_hedged" else 0,
                "n_rebalances": diag["n_rebalances"] if strategy == "delta_hedged" else 0,
                "initial_premium": diag["initial_premium"],
                "confidence_level": CONFIDENCE_LEVEL,
                "mean_rebalancing_turnover": (
                    call["rebalancing_turnover"].mean()
                    if strategy == "delta_hedged" else 0.0
                ),
                **pnl_statistics(call[col]),
            }
            summaries.append(row)
        call.insert(0, "measure", measure)
        call.insert(1, "random_seed", RANDOM_SEED)
        history.insert(0, "measure", measure)
        history.insert(1, "random_seed", RANDOM_SEED)
        distributions.append(call)
        histories.append(history)
        del put, paths

    summary = pd.DataFrame(summaries)
    summary["std_reduction_pct"] = 0.0
    for measure in ("P", "Q"):
        same = summary["measure"].eq(measure)
        base = summary.loc[same & summary["strategy"].eq("unhedged"), "pnl_std"].iloc[0]
        target = same & summary["strategy"].eq("delta_hedged")
        summary.loc[target, "std_reduction_pct"] = 100 * (
            1 - summary.loc[target, "pnl_std"] / base
        )

    validation = pd.DataFrame(validations)
    print("\nTERMINAL SHORT-CALL P&L DISTRIBUTIONS (USD PER OPTION)")
    cols = ["measure", "strategy", "mean_pnl", "pnl_std", "rmse_to_zero",
            "p05", "p95", "probability_of_loss", "std_reduction_pct"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nTAIL RISK (LOSS MEASURES)")
    print(summary[["measure", "strategy", "loss_var", "loss_es"]].to_string(
        index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nVALIDATION")
    print(validation.to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    outputs = {
        "delta_hedging_results.csv": pd.concat(distributions, ignore_index=True),
        "delta_hedging_summary.csv": summary,
        "delta_hedging_paths.csv": pd.concat(histories, ignore_index=True),
        "delta_hedging_validation.csv": validation,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("\nRESEARCH OUTPUTS")
    for name, frame in outputs.items():
        frame.to_csv(RESULTS_DIR / name, index=False)
        print(f"Saved: {name} | Shape: {frame.shape}")

    numerical = validation.loc[validation["category"].eq("NUMERICAL")]
    passed = numerical["validation_status"].eq("PASS").all()
    print(f"\nFINAL NUMERICAL STATUS: {'PASS' if passed else 'FAIL'}")
    print("Statistical Q-mean diagnostics are interpreted separately.")
    print(f"Total execution time: {perf_counter() - started:.3f}s")
    if not passed:
        raise RuntimeError("Numerical hedging validation failed.")


if __name__ == "__main__":
    main()
