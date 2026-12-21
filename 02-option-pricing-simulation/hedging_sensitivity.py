"""
One-factor delta-hedging sensitivity and model risk

Daily short-call hedge; fixed 20% trade pricing volatility in volatility
experiments; reprice for different strikes and maturities.
Zero and 10 bps proportional stock trading fees, with expiry funding.
P measures risk; Q checks the gross pricing/hedging expectation.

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
from black_scholes import black_scholes_price
from delta_hedging import ATOL, bs_delta, simulate_delta_hedge, pnl_statistics

VOLS = (.10, .15, .20, .25, .30)
STRIKES = (80., 90., 100., 110., 120.)
MATURITY_STEPS = (21, 63, 126, 252)
COST_BPS = (0, 10)
RATES = np.asarray(COST_BPS, dtype=float) / 10000
BASE = (VOLATILITY, VOLATILITY, K, N_STEPS)


def scenario_grid():
    """Return descriptive one-factor records; all share a matched baseline."""
    records = []
    for dimension, values, position in (
        ("realized_volatility", VOLS, 0),
        ("hedging_volatility", VOLS, 1),
        ("strike", STRIKES, 2),
        ("maturity", MATURITY_STEPS, 3),
    ):
        for i, value in enumerate(values, 1):
            parameters = list(BASE)
            parameters[position] = value
            actual, hedge, strike, steps = parameters
            records.append({
                "scenario_id": f"{dimension}_{i:02d}",
                "scenario_dimension": dimension, "scenario_value": value,
                "realized_volatility": actual, "hedging_volatility": hedge,
                "pricing_volatility": VOLATILITY, "strike_price": strike,
                "n_steps": steps, "maturity_years": T * steps/N_STEPS,
                "moneyness": S0/strike, "is_baseline": tuple(parameters)==BASE,
            })
    return pd.DataFrame(records)


def scenario_key(row):
    return (float(row["realized_volatility"]), float(row["hedging_volatility"]),
            float(row["strike_price"]), int(row["n_steps"]))


def stock_cost_ledger(grid, paths, strike, hedge_vol, trade_premium):
    """Generalized daily stock-trade cost basis and direct cash ledgers.

    Each rate has its own cash account. Delta rule is independent of fees.
    Stock is liquidated at maturity, and the option is cash-settled.
    """
    maturity = float(grid[-1])
    r = RISK_FREE_RATE
    delta = np.full(len(paths), float(bs_delta(S0, strike, maturity, r, hedge_vol)))
    opening = np.abs(delta)*paths[:,0]
    opening_fv = opening*np.exp(r*maturity)
    cash = trade_premium - delta*paths[:,0] - RATES[:,None]*opening
    turnover = np.zeros(len(paths))
    turnover_fv = np.zeros(len(paths))
    max_residual = 0.0
    for step in range(1, len(grid)):
        cash *= np.exp(r*(grid[step]-grid[step-1]))
        if step == len(grid)-1:
            break
        spot = paths[:,step]
        before = delta*spot + cash
        next_delta = bs_delta(spot, strike, maturity-grid[step], r, hedge_vol)
        trade = next_delta-delta
        notional = np.abs(trade)*spot
        cash -= trade*spot + RATES[:,None]*notional
        delta = next_delta
        after = delta*spot + cash
        max_residual = max(max_residual,
                           float(np.max(np.abs(after-before+RATES[:,None]*notional))))
        turnover += notional
        turnover_fv += notional*np.exp(r*(maturity-grid[step]))
    terminal = paths[:,-1]
    closing = np.abs(delta)*terminal
    payoff = np.maximum(terminal-strike,0)
    direct = cash + delta*terminal - RATES[:,None]*closing - payoff
    return (direct, opening_fv, turnover, turnover_fv, closing, delta, max_residual)


def evaluate(measure, drift, key, grid, paths, old, checks):
    actual, hedge, strike, n_steps = key
    maturity = float(grid[-1])
    r = RISK_FREE_RATE

    def check(name, passed, residual=np.nan, bps=np.nan,
              category="NUMERICAL", review=False):
        checks.append({
            "measure": measure, "realized_volatility": actual,
            "hedging_volatility": hedge, "strike_price": strike,
            "n_steps": n_steps, "cost_bps": bps,
            "category": category, "validation_check": name,
            "observed_value": residual, "validation_status":
                "PASS" if bool(passed) else ("REVIEW" if review else "FAIL"),
        })

    # The booked premium always uses the pricing convention, not the hedge
    # model volatility. Under Q, the true-vol price is the fair benchmark.
    trade_premium = float(black_scholes_price(
        S0,strike,maturity,r,VOLATILITY,q=0.,option_type="call"))
    fair_premium = float(black_scholes_price(
        S0,strike,maturity,r,actual,q=0.,option_type="call"))
    gross_frame, _, diag = simulate_delta_hedge(
        grid, paths, strike, r, hedge, option_type="call", rebalance_interval=1)
    # Task 4.1 engine initially prices using hedge volatility. Adjust its
    # terminal wealth by the FV difference in the actual booked premium.
    premium_adjustment = (trade_premium-diag["initial_premium"])*np.exp(r*maturity)
    gross = gross_frame["hedged_pnl"].to_numpy(float)+premium_adjustment
    q_expected = (trade_premium-fair_premium)*np.exp(r*maturity)
    fair_gross = gross-q_expected

    direct, open_fv, turnover, rebal_fv, closing, terminal_delta, self_financing = (
        stock_cost_ledger(grid,paths,strike,hedge,trade_premium))
    cost_basis = open_fv+rebal_fv+closing
    check("daily_rebalance_count", diag["n_rebalances"]==n_steps-1, diag["n_rebalances"])
    check("initial_engine_net_value_zero", diag["initial_residual"]<=ATOL,
          diag["initial_residual"])
    check("gross_engine_self_financing",diag["self_financing_residual"]<=ATOL,
          diag["self_financing_residual"])
    check("gross_discounted_gain_identity",diag["discounted_gain_residual"]<=ATOL,
          diag["discounted_gain_residual"])
    check("fee_adjusted_wealth_identity", self_financing<=ATOL,self_financing)
    residual = float(np.max(np.abs(terminal_delta-gross_frame["terminal_stock_position"])))
    check("terminal_position_identity",residual<=ATOL,residual)
    residual = float(np.max(np.abs(turnover-gross_frame["rebalancing_turnover"])))
    check("turnover_identity",residual<=ATOL,residual)
    check("finite_nonnegative_cost_basis",
          np.isfinite(cost_basis).all() and np.all(cost_basis>=0))

    if key==BASE:
        # Baseline market paths, gross P&L, and all fee components must
        # reconcile to the previously completed transaction cost experiment.
        pairs = (
            (paths[:,-1], "terminal_price"),
            (gross_frame["option_payoff"].to_numpy(), "option_payoff"),
            (gross, "gross_pnl_daily"),
            (open_fv,"opening_fv_notional"),
            (turnover,"rebalance_notional_daily"),
            (rebal_fv,"rebalance_fv_notional_daily"),
            (closing,"closing_notional_daily"),
        )
        consistent_keys = (len(old)==N_PATHS
                           and np.array_equal(old["path_id"],np.arange(N_PATHS))
                           and old["random_seed"].eq(RANDOM_SEED).all())
        residual = (max(float(np.max(np.abs(a-old[b].to_numpy()))) for a,b in pairs)
                    if consistent_keys else np.inf)
        check("task_4_3_pathwise_baseline_reconciliation",
              consistent_keys and residual<=ATOL,residual,category="CROSS_FILE")

    if measure=="Q":
        # For self-financing trading under Q the expected gross P&L is
        # exactly the FV difference between booked and true-vol prices.
        se = np.std(gross,ddof=1)/np.sqrt(len(gross))
        z = float((np.mean(gross)-q_expected)/se) if se>0 else np.nan
        critical=norm.ppf((1+CONFIDENCE_LEVEL)/2)
        check("gross_q_mean_vs_fair_price_difference",np.isfinite(z) and abs(z)<=critical,
              z,0,category="STATISTICAL",review=True)

    rows=[]
    gross_std = float(np.std(gross,ddof=1))
    gross_rmse = float(np.sqrt(np.mean(gross**2)))
    for i,bps in enumerate(COST_BPS):
        terminal_cost=RATES[i]*cost_basis
        net=gross-terminal_cost
        stats=pnl_statistics(net,CONFIDENCE_LEVEL)
        residual=float(np.max(np.abs(net-direct[i])))
        check("direct_cash_ledger_reconciliation",residual<=ATOL,residual,bps)
        check("finite_pnl_and_nonnegative_cost",np.isfinite(net).all()
              and np.isfinite(terminal_cost).all() and (terminal_cost>=0).all(),bps=bps)
        check("net_pnl_not_above_gross",np.all(net<=gross+ATOL),bps=bps)
        mean_residual=abs(stats["mean_pnl"]+float(np.mean(terminal_cost))-float(np.mean(gross)))
        check("mean_gross_minus_cost_identity",mean_residual<=ATOL,mean_residual,bps)
        rmse_residual=abs(stats["rmse_to_zero"]**2-
                          (stats["mean_pnl"]**2+stats["pnl_std"]**2*(len(net)-1)/len(net)))
        check("rmse_bias_variance_identity",rmse_residual<=ATOL,rmse_residual,bps)
        if bps==0:
            check("zero_cost_identity",np.array_equal(net,gross),bps=bps)
        rows.append({
            "measure":measure,"price_drift":drift,"cost_bps":bps,
            "transaction_cost_rate":RATES[i],"n_paths":N_PATHS,
            "random_seed":RANDOM_SEED,"option_type":"call","position":"short",
            "spot_price":S0,"risk_free_rate":r,"n_rebalances":n_steps-1,
            "confidence_level":CONFIDENCE_LEVEL,"trade_premium":trade_premium,
            "true_vol_fair_premium":fair_premium,"q_expected_gross_pnl":q_expected,
            "mean_gross_pnl":float(np.mean(gross)),"gross_pnl_std":gross_std,
            "gross_rmse":gross_rmse,
            "fair_premium_gross_mean":float(np.mean(fair_gross)),
            "fair_premium_gross_rmse":float(np.sqrt(np.mean(fair_gross**2))),
            "mean_terminal_cost":float(np.mean(terminal_cost)),
            "mean_internal_turnover":float(np.mean(turnover)),
            "rmse_pct_of_premium":100*stats["rmse_to_zero"]/trade_premium,
            **stats,
        })
    return rows


def run_measure(measure,drift,scenarios,prior,checks):
    print(f"\nGenerating common {measure} paths | drift={drift:.2%}",flush=True)
    base_grid,base_paths=simulate_gbm_paths(
        S0,T,drift,VOLATILITY,N_PATHS,N_STEPS,seed=RANDOM_SEED)
    old=prior.loc[prior["measure"].eq(measure)].sort_values("path_id")
    # Verify common Brownian shocks on an evenly distributed sample.
    indices=np.linspace(0,N_PATHS-1,min(32,N_PATHS),dtype=int)
    reference=(np.log(base_paths[indices]/S0)-
               (drift-.5*VOLATILITY**2)*base_grid)/VOLATILITY
    cache={}
    keys=list(dict.fromkeys(scenario_key(row) for _,row in scenarios.iterrows()))
    for actual in sorted({key[0] for key in keys}):
        if actual==VOLATILITY:
            grid,paths=base_grid,base_paths
        else:
            grid,paths=simulate_gbm_paths(
                S0,T,drift,actual,N_PATHS,N_STEPS,seed=RANDOM_SEED)
        observed=(np.log(paths[indices]/S0)-(drift-.5*actual**2)*grid)/actual
        residual=float(np.max(np.abs(observed-reference)))
        passed=(np.array_equal(grid,base_grid) and paths.shape==(N_PATHS,N_STEPS+1)
                and residual<=ATOL)
        checks.append({
            "measure":measure,"realized_volatility":actual,
            "hedging_volatility":np.nan,"strike_price":np.nan,
            "n_steps":N_STEPS,"cost_bps":np.nan,"category":"NUMERICAL",
            "validation_check":"common_brownian_shocks_sample",
            "observed_value":residual,"validation_status":"PASS" if passed else "FAIL"})
        if not passed:
            raise RuntimeError("Common random number check failed.")
        for key in [k for k in keys if k[0]==actual]:
            print(f"  {measure} | actual={key[0]:.0%} | hedge={key[1]:.0%} | "
                  f"strike={key[2]:.0f} | days={key[3]}",flush=True)
            cache[key]=evaluate(measure,drift,key,grid[:key[3]+1],
                                paths[:,:key[3]+1],old,checks)
        if actual!=VOLATILITY:
            del paths

    # The same baseline appears on each one-factor axis; run once, export
    # the cached result with the corresponding scenario labels.
    rows=[]
    for _,row in scenarios.iterrows():
        for value in cache[scenario_key(row)]:
            rows.append({**row.to_dict(),**value})
    return rows


def main():
    if (DIVIDEND_YIELD!=0 or N_STEPS!=252 or not np.isclose(T,1)
            or not np.isclose(VOLATILITY,.20) or not np.isclose(K,100)
            or not np.isclose(S0,100)):
        raise ValueError("Task 4.4 expects the existing 1-year ATM, 20%-vol baseline.")
    prior_path=RESULTS_DIR/"hedging_cost_components.csv"
    if not prior_path.exists():
        raise FileNotFoundError("Run hedging_transaction_costs.py first.")
    prior=pd.read_csv(prior_path,usecols=[
        "measure","random_seed","path_id","terminal_price","option_payoff",
        "gross_pnl_daily","opening_fv_notional","rebalance_notional_daily",
        "rebalance_fv_notional_daily","closing_notional_daily"])
    started=perf_counter()
    scenarios=scenario_grid()
    keys={scenario_key(row) for _,row in scenarios.iterrows()}
    print("="*76)
    print("DELTA HEDGING — MODEL RISK & CONTRACT SENSITIVITY")
    print("="*76)
    print(f"Scenario records: {len(scenarios)} | Unique parameter combinations: {len(keys)}")
    print(f"Paths per measure: {N_PATHS:,} | Seed: {RANDOM_SEED} | Cost levels: {list(COST_BPS)} bps")
    print("Daily hedge | Constant trade pricing volatility: 20% | Zero dividends")
    checks=[]; rows=[]
    for measure,drift in (("P",PHYSICAL_DRIFT),("Q",RISK_FREE_RATE)):
        rows.extend(run_measure(measure,drift,scenarios,prior,checks))
    summary=pd.DataFrame(rows)
    validation=pd.DataFrame(checks)
    expected={(m,s,b) for m in ("P","Q") for s in scenarios["scenario_id"] for b in COST_BPS}
    actual=set(summary[["measure","scenario_id","cost_bps"]].itertuples(index=False,name=None))
    baseline=summary.loc[summary["is_baseline"]]
    metrics=["mean_pnl","pnl_std","rmse_to_zero","loss_var","loss_es","mean_terminal_cost"]
    baseline_consistent=all(np.allclose(g[metrics].to_numpy(),g[metrics].iloc[0].to_numpy(),
                                        rtol=0,atol=ATOL)
                            for _,g in baseline.groupby(["measure","cost_bps"]))
    vol_rows=summary.loc[summary["scenario_dimension"].isin(
        ["realized_volatility","hedging_volatility"])]
    premium_fixed=np.allclose(
        vol_rows["trade_premium"],vol_rows["trade_premium"].iloc[0],
        rtol=0,atol=ATOL)
    structural=[]
    for name,passed in (
        ("complete_unique_scenario_grid",actual==expected and len(summary)==len(expected)),
        ("finite_summary_statistics",np.isfinite(summary.select_dtypes(include="number")).all().all()),
        ("baseline_consistency_across_dimensions",baseline_consistent),
        ("fixed_trade_premium_in_volatility_experiments",premium_fixed),
        ("unique_parameter_combination_count",len(keys)==16),
        ("complete_baseline_rows",len(baseline)==16),
    ):
        structural.append({"measure":"all","category":"STRUCTURAL","validation_check":name,
                           "validation_status":"PASS" if passed else "FAIL"})
    validation=pd.concat([validation,pd.DataFrame(structural)],ignore_index=True)

    p=summary.loc[summary["measure"].eq("P")]
    for i,(dimension,group) in enumerate(p.groupby("scenario_dimension",sort=False),1):
        print(f"\n{i}. {dimension.upper()} — PHYSICAL MEASURE")
        cols=["scenario_value","cost_bps","trade_premium","mean_gross_pnl",
              "mean_terminal_cost","mean_pnl","pnl_std","rmse_to_zero","loss_es"]
        print(group[cols].sort_values(["cost_bps","scenario_value"])
              .to_string(index=False,float_format=lambda v:f"{v:.6f}"))
    print("\nRISK-NEUTRAL EXPECTATION DIAGNOSTICS — UNIQUE PARAMETERS")
    q=summary.loc[summary["measure"].eq("Q") & summary["cost_bps"].eq(0)]
    q=q.drop_duplicates(["realized_volatility","hedging_volatility","strike_price","n_steps"])
    print(q[["realized_volatility","hedging_volatility","strike_price","n_steps",
             "mean_gross_pnl","q_expected_gross_pnl","fair_premium_gross_rmse"]]
          .to_string(index=False,float_format=lambda v:f"{v:.6f}"))
    print("\nVALIDATION STATUS")
    print(pd.crosstab(validation["category"],validation["validation_status"]).to_string())
    review=validation.loc[validation["validation_status"].eq("REVIEW")]
    if not review.empty:
        print("\nStatistical review items (not numerical failures):")
        print(review.to_string(index=False))
    failed=validation.loc[validation["validation_status"].eq("FAIL")]
    if not failed.empty:
        print(failed.to_string(index=False))
        raise RuntimeError("Sensitivity validation failed; new exports not written.")
    print("\nRESEARCH OUTPUTS")
    for name,frame in (
        ("hedging_sensitivity_scenarios.csv",scenarios),
        ("hedging_sensitivity_summary.csv",summary),
        ("hedging_sensitivity_validation.csv",validation),
    ):
        frame.to_csv(RESULTS_DIR/name,index=False)
        print(f"Saved: {name} | Shape: {frame.shape}")
    print("\nFINAL NUMERICAL STATUS: PASS")
    print("Statistical Q tests compare gross P&L to the fair-price difference, not always zero.")
    print(f"Total execution time: {perf_counter()-started:.3f}s")


if __name__=="__main__":
    main()
