"""
Proportional stock trading costs and discrete delta hedge risk

The same Black-Scholes delta rule and simulated paths are used at every
cost level. Costs are funded from cash, including inception and maturity
stock trades. Options settle in cash. No option execution fees, fixed
commissions, market impact, dividends or financing constraints.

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
from delta_hedging import ATOL, bs_delta, simulate_delta_hedge, pnl_statistics
from hedging_frequency import FREQUENCIES, STRATEGIES

COST_BPS = (0, 1, 5, 10, 25, 50)
COST_RATES = np.asarray(COST_BPS, dtype=float) / 10000.0


def cost_basis_and_cash_ledger(grid, paths, interval, premium, initial_delta):
    """Compute stock-trade notionals and independently simulate net cash.

    Each fee is proportional to absolute stock trade notional.
    Terminal-valued notional times the fee rate is the terminal cost.
    The separate cash ledger tests that the cost-overlay identity agrees
    with directly debiting fees at their actual trade times.
    """
    n_paths, n_cols = paths.shape
    n_steps = n_cols - 1
    maturity = float(grid[-1])
    rate = RISK_FREE_RATE
    rates = COST_RATES[:, None]
    delta = np.full(n_paths, initial_delta, dtype=float)
    opening = np.abs(delta) * paths[:, 0]
    opening_fv = opening * np.exp(rate * maturity)
    rebalance = np.zeros(n_paths)
    rebalance_fv = np.zeros(n_paths)

    # Cash account for each cost rate, with the initial fees paid at t=0.
    cash = premium - delta * paths[:, 0] - rates * opening
    last_time = grid[0]
    max_cash_trade_residual = 0.0
    n_rebalances = 0

    for step in range(interval, n_steps, interval):
        time = grid[step]
        spot = paths[:, step]
        cash *= np.exp(rate * (time - last_time))
        before = delta * spot + cash
        new_delta = bs_delta(spot, K, maturity-time, rate, VOLATILITY,
                             option_type="call")
        trade = new_delta - delta
        notional = np.abs(trade) * spot
        cash -= trade * spot + rates * notional
        delta = new_delta
        after = delta * spot + cash
        residual = np.max(np.abs(after - before + rates * notional))
        max_cash_trade_residual = max(max_cash_trade_residual, float(residual))
        rebalance += notional
        rebalance_fv += notional * np.exp(rate * (maturity-time))
        n_rebalances += 1
        last_time = time

    # Liquidate existing stock at maturity, without an unnecessary rehedge.
    terminal = paths[:, -1]
    cash *= np.exp(rate * (maturity-last_time))
    closing = np.abs(delta) * terminal
    payoff = np.maximum(terminal-K, 0.0)
    ledger_net_pnl = cash + delta * terminal - rates * closing - payoff

    return {
        "opening_notional": opening,
        "opening_fv_notional": opening_fv,
        "rebalance_notional": rebalance,
        "rebalance_fv_notional": rebalance_fv,
        "closing_notional": closing,
        "terminal_position": delta,
        "n_rebalances": n_rebalances,
        "ledger_net_pnl": ledger_net_pnl,
        "max_cash_trade_residual": max_cash_trade_residual,
    }


def summarize(measure, drift, strategy, count, interval, bps, gross, basis):
    """One cost/frequency cell; preserve gross versus net P&L distinction."""
    c = bps / 10000
    open_fee = c * basis["opening_notional"]
    rebal_fee = c * basis["rebalance_notional"]
    close_fee = c * basis["closing_notional"]
    nominal = open_fee + rebal_fee + close_fee
    terminal_fee = c * (basis["opening_fv_notional"] +
                        basis["rebalance_fv_notional"] + basis["closing_notional"])
    net = gross - terminal_fee
    cov = float(np.cov(gross, terminal_fee, ddof=1)[0, 1])
    return {
        "measure": measure, "strategy": strategy, "option_type": "call",
        "position": "short", "price_drift": drift, "spot_price": S0,
        "strike_price": K, "maturity_years": T, "risk_free_rate": RISK_FREE_RATE,
        "realized_volatility": VOLATILITY, "hedging_volatility": VOLATILITY,
        "cost_bps": bps, "transaction_cost_rate": c,
        "n_paths": len(gross), "n_steps": N_STEPS, "random_seed": RANDOM_SEED,
        "rebalance_interval": interval, "n_rebalances": count,
        "confidence_level": CONFIDENCE_LEVEL,
        "mean_gross_pnl": float(np.mean(gross)),
        "gross_pnl_std": float(np.std(gross, ddof=1)),
        "gross_rmse": float(np.sqrt(np.mean(gross**2))),
        "mean_opening_fee": float(np.mean(open_fee)),
        "mean_rebalancing_fee": float(np.mean(rebal_fee)),
        "mean_closing_fee": float(np.mean(close_fee)),
        "mean_nominal_cost": float(np.mean(nominal)),
        "mean_terminal_cost": float(np.mean(terminal_fee)),
        "mean_financing_cost": float(np.mean(terminal_fee - nominal)),
        "terminal_cost_std": float(np.std(terminal_fee, ddof=1)),
        "gross_cost_covariance": cov,
        "mean_internal_turnover": float(np.mean(basis["rebalance_notional"])),
        "mean_total_turnover": float(np.mean(
            basis["opening_notional"] + basis["rebalance_notional"] + basis["closing_notional"])),
        **pnl_statistics(net, CONFIDENCE_LEVEL),
    }, net, terminal_fee


def run_measure(measure, drift, old):
    print(f"\nSimulating shared {measure} paths | drift {drift:.2%}", flush=True)
    grid, paths = simulate_gbm_paths(
        S0, T, drift, VOLATILITY, N_PATHS, N_STEPS, seed=RANDOM_SEED)
    old = old.loc[old["measure"].eq(measure)].sort_values("path_id")
    rows, checks = [], []
    records = {
        "measure": measure, "random_seed": RANDOM_SEED,
        "path_id": np.arange(N_PATHS), "terminal_price": paths[:, -1],
        "option_payoff": np.maximum(paths[:, -1]-K, 0.0),
    }

    def check(strategy, name, condition, residual=np.nan, bps=np.nan,
              category="NUMERICAL", review=False):
        checks.append({
            "measure": measure, "strategy": strategy, "cost_bps": bps,
            "category": category, "validation_check": name,
            "observed_value": residual,
            "validation_status": "PASS" if bool(condition) else
                                 ("REVIEW" if review else "FAIL"),
        })

    same = (len(old) == N_PATHS
            and np.array_equal(old["path_id"], records["path_id"])
            and old["random_seed"].eq(RANDOM_SEED).all()
            and np.allclose(old["terminal_price"], records["terminal_price"], rtol=0, atol=ATOL)
            and np.allclose(old["option_payoff"], records["option_payoff"], rtol=0, atol=ATOL))
    check("all", "task_4_2_shared_paths", same, category="CROSS_FILE")
    if not same:
        raise RuntimeError(f"{measure}: Task 4.2 market paths differ. Rerun Task 4.2 first.")

    def evaluate(strategy, count, interval, gross, basis):
        previous_net = None
        for j, bps in enumerate(COST_BPS):
            row, net, cost = summarize(measure, drift, strategy, count, interval, bps, gross, basis)
            rows.append(row)
            direct_net = basis["ledger_net_pnl"][j]
            residual = float(np.max(np.abs(net - direct_net)))
            check(strategy, "direct_cash_ledger_reconciliation", residual <= ATOL, residual, bps)
            check(strategy, "finite_net_pnl_and_nonnegative_cost",
                  np.isfinite(net).all() and np.isfinite(cost).all()
                  and (cost >= 0).all(), bps=bps)
            residual = abs(row["mean_pnl"] + row["mean_terminal_cost"] - row["mean_gross_pnl"])
            check(strategy, "mean_gross_minus_cost_identity", residual <= ATOL, residual, bps)
            variance = (row["gross_pnl_std"]**2 + row["terminal_cost_std"]**2
                        - 2*row["gross_cost_covariance"])
            residual = abs(row["pnl_std"]**2 - variance)
            check(strategy, "net_variance_decomposition", residual <= ATOL, residual, bps)
            residual = abs(row["rmse_to_zero"]**2 -
                           (row["mean_pnl"]**2 + row["pnl_std"]**2 * (len(net)-1)/len(net)))
            check(strategy, "rmse_bias_variance_identity", residual <= ATOL, residual, bps)
            check(strategy, "nonpositive_cost_impact", np.all(net <= gross+ATOL), bps=bps)
            if bps == 0:
                residual = float(np.max(np.abs(net-gross)))
                check(strategy, "zero_cost_identity", residual <= ATOL, residual, bps)
            if previous_net is not None:
                check(strategy, "pathwise_pnl_nonincreasing_with_cost",
                      np.all(net <= previous_net+ATOL), bps=bps)
            previous_net = net
        if measure == "Q":
            se = np.std(gross, ddof=1) / np.sqrt(len(gross))
            z = float(np.mean(gross)/se) if se > 0 else np.nan
            critical = norm.ppf((1 + CONFIDENCE_LEVEL)/2)
            check(strategy, "gross_pnl_mean_zero_under_q",
                  np.isfinite(z) and abs(z) <= critical, z, 0,
                  category="STATISTICAL", review=True)

    for strategy, interval in FREQUENCIES:
        print(f"  {measure} | {strategy:9s} | {len(COST_BPS)} cost levels", flush=True)
        gross_frame, _, diag = simulate_delta_hedge(
            grid, paths, K, RISK_FREE_RATE, VOLATILITY,
            option_type="call", rebalance_interval=interval)
        gross = gross_frame["hedged_pnl"].to_numpy()
        basis = cost_basis_and_cash_ledger(grid, paths, interval,
                                          diag["initial_premium"], diag["initial_delta"])
        if "gross_pnl_unhedged" not in records:
            no_hedge = gross_frame["unhedged_pnl"].to_numpy()
            records["gross_pnl_unhedged"] = no_hedge
            records["opening_notional"] = basis["opening_notional"]
            records["opening_fv_notional"] = basis["opening_fv_notional"]
            zeros = np.zeros(N_PATHS)
            unhedged_basis = {key: zeros for key in (
                "opening_notional", "opening_fv_notional", "rebalance_notional",
                "rebalance_fv_notional", "closing_notional")}
            unhedged_basis["ledger_net_pnl"] = np.broadcast_to(
                no_hedge, (len(COST_BPS), N_PATHS))
            evaluate("unhedged", 0, 0, no_hedge, unhedged_basis)
            residual = float(np.max(np.abs(no_hedge-old["pnl_unhedged"].to_numpy())))
            check("unhedged", "task_4_2_gross_pnl_reconciliation",
                  residual <= ATOL, residual, category="CROSS_FILE")

        records[f"gross_pnl_{strategy}"] = gross
        for key in ("rebalance_notional", "rebalance_fv_notional", "closing_notional"):
            records[f"{key}_{strategy}"] = basis[key]

        residual = float(max(np.max(np.abs(gross-old[f"pnl_{strategy}"].to_numpy())),
                             np.max(np.abs(basis["rebalance_notional"]-
                                           old[f"turnover_{strategy}"].to_numpy()))))
        check(strategy, "task_4_2_gross_pnl_and_turnover_reconciliation",
              residual <= ATOL, residual, category="CROSS_FILE")
        residual = float(np.max(np.abs(basis["terminal_position"] -
                                       gross_frame["terminal_stock_position"])))
        check(strategy, "same_terminal_stock_position", residual <= ATOL, residual)
        check(strategy, "same_pre_expiry_schedule",
              basis["n_rebalances"] == diag["n_rebalances"] == (N_STEPS-1)//interval,
              basis["n_rebalances"])
        check(strategy, "fee_adjusted_self_financing_trade_identity",
              basis["max_cash_trade_residual"] <= ATOL, basis["max_cash_trade_residual"])
        check(strategy, "finite_nonnegative_trade_notionals",
              all(np.isfinite(basis[key]).all() and (basis[key]>=0).all()
                  for key in ("opening_notional", "opening_fv_notional",
                              "rebalance_notional", "rebalance_fv_notional", "closing_notional")))
        if strategy == "static":
            check(strategy, "static_no_internal_transaction_cost",
                  np.all(basis["rebalance_notional"]==0)
                  and np.all(basis["rebalance_fv_notional"]==0))
        evaluate(strategy, basis["n_rebalances"], interval, gross, basis)

    summary = pd.DataFrame(rows)
    # Under Q, only gross P&L is expected to have mean zero. Net P&L
    # includes costs and therefore must not be forced to have mean zero.
    return pd.DataFrame(records), summary, pd.DataFrame(checks)


def tradeoff_table(summary):
    """Identify best observed hedged schedules for distinct risk objectives."""
    records = []
    for (measure, bps), group in summary.groupby(["measure", "cost_bps"], sort=True):
        hedged = group.loc[group["strategy"].ne("unhedged")]
        rmse = hedged.loc[hedged["rmse_to_zero"].idxmin()]
        es = hedged.loc[hedged["loss_es"].idxmin()]
        daily = hedged.loc[hedged["strategy"].eq("daily")].iloc[0]
        records.append({
            "measure": measure, "cost_bps": bps,
            "min_rmse_strategy": rmse["strategy"], "min_net_rmse": rmse["rmse_to_zero"],
            "min_es_strategy": es["strategy"], "min_net_es": es["loss_es"],
            "daily_net_rmse": daily["rmse_to_zero"], "daily_net_es": daily["loss_es"],
            "daily_mean_terminal_cost": daily["mean_terminal_cost"],
        })
    return pd.DataFrame(records)


def main():
    if DIVIDEND_YIELD != 0 or N_STEPS != 252:
        raise ValueError("Task 4.3 requires the existing zero-dividend 252-step baseline.")
    prior = RESULTS_DIR / "hedging_frequency_results.csv"
    if not prior.exists():
        raise FileNotFoundError("Run hedging_frequency.py to generate the Task 4.2 baseline.")
    old = pd.read_csv(prior)
    started = perf_counter()
    print("="*76)
    print("DELTA HEDGING — TRANSACTION COSTS & HEDGING ERROR")
    print("="*76)
    print(f"Paths per measure: {N_PATHS:,} | Seed: {RANDOM_SEED} | Trading steps: {N_STEPS}")
    print(f"Transaction costs (bps per stock trade): {list(COST_BPS)}")
    print("Costs include opening, internal rebalancing and maturity liquidation.")
    print("All costs are accumulated to expiry using the risk-free rate.")
    raws, summaries, validations = [], [], []
    for measure, drift in (("P", PHYSICAL_DRIFT), ("Q", RISK_FREE_RATE)):
        raw, summary, validation = run_measure(measure, drift, old)
        raws.append(raw); summaries.append(summary); validations.append(validation)
    raw = pd.concat(raws, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    validation = pd.concat(validations, ignore_index=True)
    tradeoff = tradeoff_table(summary)

    expected = {(m, s, b) for m in ("P", "Q") for s in STRATEGIES for b in COST_BPS}
    actual = set(summary[["measure", "strategy", "cost_bps"]].itertuples(index=False, name=None))
    extra = []
    for name, passed in (
        ("complete_unique_experiment_grid", actual == expected and len(summary)==len(expected)),
        ("unique_pathwise_records", len(raw)==2*N_PATHS and
         not raw.duplicated(["measure", "path_id"]).any()),
        ("finite_summary_statistics", np.isfinite(summary.select_dtypes(include="number")).all().all()),
        ("complete_tradeoff_grid", len(tradeoff)==2*len(COST_BPS)),
    ):
        extra.append({"measure":"all", "strategy":"all", "cost_bps":np.nan,
                      "category":"STRUCTURAL", "validation_check":name,
                      "observed_value":np.nan, "validation_status":"PASS" if passed else "FAIL"})
    validation = pd.concat([validation, pd.DataFrame(extra)], ignore_index=True)

    p = summary.loc[summary["measure"].eq("P")].copy()
    print("\nA. ZERO-COST VERSUS 10 BPS (PHYSICAL MEASURE)")
    cols = ["strategy", "cost_bps", "mean_gross_pnl", "mean_terminal_cost",
            "mean_pnl", "pnl_std", "rmse_to_zero", "loss_var", "loss_es"]
    print(p.loc[p["cost_bps"].isin([0, 10]), cols].sort_values(
        "cost_bps", kind="stable").to_string(index=False, float_format=lambda v:f"{v:.6f}"))
    print("\nB. NET RMSE ACROSS COST SCENARIOS (P)")
    print(p.pivot(index="cost_bps", columns="strategy", values="rmse_to_zero")
          .reindex(columns=list(STRATEGIES)).to_string(float_format=lambda v:f"{v:.6f}"))
    print("\nC. MEAN TERMINAL TRANSACTION COSTS (P)")
    print(p.pivot(index="cost_bps", columns="strategy", values="mean_terminal_cost")
          .reindex(columns=list(STRATEGIES)).to_string(float_format=lambda v:f"{v:.6f}"))
    print("\nD. LOWEST OBSERVED NET RMSE AND ES AMONG TESTED HEDGES (P)")
    print(tradeoff.loc[tradeoff["measure"].eq("P")].drop(columns="measure")
          .to_string(index=False, float_format=lambda v:f"{v:.6f}"))
    print("\nE. VALIDATION STATUS")
    print(pd.crosstab(validation["category"], validation["validation_status"]).to_string())
    reviews = validation.loc[validation["validation_status"].eq("REVIEW")]
    if not reviews.empty:
        print("\nStatistical review items:")
        print(reviews.to_string(index=False))
    failed = validation.loc[validation["validation_status"].eq("FAIL")]
    if not failed.empty:
        print(failed.to_string(index=False))
        raise RuntimeError("Transaction cost validation failed; new exports not written.")

    # Store cost basis rather than 72 duplicated path ensembles. Every
    # scenario can be reconstructed exactly via gross_pnl - rate * FV basis.
    print("\nF. RESEARCH OUTPUTS")
    for name, frame in (
        ("hedging_cost_components.csv", raw),
        ("hedging_cost_summary.csv", summary),
        ("hedging_cost_tradeoff.csv", tradeoff),
        ("hedging_cost_validation.csv", validation),
    ):
        path = RESULTS_DIR / name
        frame.to_csv(path, index=False)
        print(f"Saved: {name} | Shape: {frame.shape} | {path.stat().st_size/1e6:.2f} MB")
    print("\nFINAL NUMERICAL STATUS: PASS")
    print("Q mean-zero diagnostics concern gross P&L only.")
    print("Lowest observed metrics are conditional on the tested schedules and cost grid.")
    print(f"Total execution time: {perf_counter()-started:.3f}s")


if __name__ == "__main__":
    main()
