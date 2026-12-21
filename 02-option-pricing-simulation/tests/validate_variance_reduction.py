
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import norm

RESULTS = Path(__file__).resolve().parents[1] / "results"
BUDGETS = (10_000, 50_000, 100_000)
SEEDS = (42, 123, 2024, 2025, 2026)
SHIFTS = (0., 1., 2., 3., 4.)

GROUP = ["experiment", "contract_id", "method", "shift", "n_paths"]
KEY = GROUP + ["random_seed"]
BASE_KEY = ["experiment", "contract_id", "n_paths", "random_seed"]
CONTRACTS = [f"{p}_{s}" for p, s in product(
    ("european", "arithmetic", "geometric"), ("call", "put")
)]


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def close(actual, expected, message):
    np.testing.assert_allclose(
        actual, expected, rtol=1e-9, atol=1e-12,
        equal_nan=True, err_msg=message,
    )


def validate_csv_grid(d, s, v, i):
    """Verify the exact expected experiment grid and exported subsets."""
    require(d.shape == (315, 51), "Unexpected experiment CSV dimensions.")
    require(s.shape == (63, 36), "Unexpected summary CSV dimensions.")
    require(v.shape == (25, 2), "Unexpected engine validation CSV dimensions.")
    require(i.shape == (15, 36), "Unexpected importance CSV dimensions.")
    require(v["validation_status"].eq("PASS").all(),
            "Engine numerical/structural checks did not all pass.")
    require(v["validation_check"].is_unique, "Duplicate validation checks.")

    combinations = []
    for c in CONTRACTS:
        methods = ["plain", "antithetic"]
        if not c.startswith("geometric"):
            methods.append("control_variate")
        combinations.extend(("path_based", c, m, 0.) for m in methods)
    combinations.extend(
        ("rare_event_direct", "deep_otm_geometric_call",
         "plain" if shift == 0 else "importance_sampling", shift)
        for shift in SHIFTS
    )
    expected = {
        (*combo, n, seed)
        for combo in combinations for n in BUDGETS for seed in SEEDS
    }
    actual = set(d[KEY].itertuples(index=False, name=None))
    require(not d.duplicated(KEY).any(), "Duplicate experiment keys.")
    require(actual == expected, "Missing, unexpected or incorrect experiments.")
    require(not s.duplicated(GROUP).any(), "Duplicate summary keys.")
    require(set(s[GROUP].itertuples(index=False, name=None)) ==
            {k[:-1] for k in expected}, "Summary grid does not match raw grid.")

    selected = s.loc[s["experiment"].eq("rare_event_direct")]
    pd.testing.assert_frame_equal(
        selected.sort_values(GROUP).reset_index(drop=True),
        i.sort_values(GROUP).reset_index(drop=True),
        check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-12,
    )
    print("CSV dimensions, exact experiment grid, engine status and subset: PASS")


def validate_pricing_and_efficiency(d):
    """Independently reconcile each estimate with its matched MC baseline."""
    require(np.isfinite(d[["option_price", "standard_error",
                           "runtime_seconds"]]).all().all(),
            "Non-finite core pricing statistics.")
    require(d["standard_error"].ge(0).all(), "Negative standard error.")
    require(d["runtime_seconds"].gt(0).all(), "Non-positive runtime.")

    baseline = d.loc[d["method"].eq("plain"),
                     BASE_KEY + ["standard_error", "runtime_seconds", "option_price"]]
    baseline = baseline.rename(columns={
        "standard_error": "matched_se",
        "runtime_seconds": "matched_time",
        "option_price": "matched_price",
    })
    joined = d.merge(baseline, on=BASE_KEY, how="left", validate="many_to_one")
    require(joined["matched_se"].notna().all(), "Missing baseline.")
    close(joined["baseline_se"], joined["matched_se"], "Baseline SE mismatch.")
    close(joined["baseline_runtime_seconds"], joined["matched_time"],
          "Baseline runtime mismatch.")

    se, base = joined["standard_error"], joined["matched_se"]
    valid = (se > 0) & (base > 0)
    ratio = (base.where(valid) / se.where(valid)) ** 2
    close(joined["variance_reduction_ratio"], ratio, "VRR mismatch.")
    close(joined["se_reduction_pct"], 100 * (1 - se.where(valid) / base.where(valid)),
          "SE reduction mismatch.")
    close(joined["equivalent_plain_paths"], joined["n_paths"] * ratio,
          "Equivalent path count mismatch.")
    close(joined["variance_time_efficiency"],
          ratio * joined["matched_time"] / joined["runtime_seconds"],
          "Variance-time efficiency mismatch.")

    close(d["signed_error"], d["option_price"] - d["analytical_price"],
          "Signed pricing error mismatch.")
    close(d["z_score"], (d["option_price"] - d["analytical_price"]) / se.where(se > 0),
          "Pricing z-score mismatch.")
    half = norm.ppf((1 + d["confidence_level"]) / 2) * d["standard_error"]
    close(d["ci_half_width"], half, "CI half-width mismatch.")
    close(d["ci_lower"], d["option_price"] - half, "CI lower bound mismatch.")
    close(d["ci_upper"], d["option_price"] + half, "CI upper bound mismatch.")
    covered = (d["analytical_price"] >= d["ci_lower"]) & (
        d["analytical_price"] <= d["ci_upper"])
    expected = np.where(se.eq(0), "DEGENERATE",
                np.where(d["analytical_price"].isna(), "NO_ANALYTICAL_BENCHMARK",
                np.where(covered, "PASS", "REVIEW")))
    require(np.array_equal(d["validation_status"].to_numpy(), expected),
            "Statistical diagnostic status mismatch.")
    print("Matched baselines, efficiency metrics, CIs and pricing status: PASS")
    return joined


def validate_summary(d, s):
    """Recompute aggregate statistics independently from raw records."""
    g = d.groupby(GROUP, sort=False)
    calculated = g.agg(
        n_seeds=("random_seed", "size"),
        mean_option_price=("option_price", "mean"),
        empirical_price_std=("option_price", "std"),
        mean_standard_error=("standard_error", "mean"),
        mean_runtime_seconds=("runtime_seconds", "mean"),
        baseline_mean_runtime_seconds=("baseline_runtime_seconds", "mean"),
        analytical_price=("analytical_price", "first"),
    )
    calculated["rms_standard_error"] = g["standard_error"].apply(
        lambda x: np.sqrt(np.mean(x ** 2)))
    calculated["baseline_rms_standard_error"] = g["baseline_se"].apply(
        lambda x: np.sqrt(np.mean(x ** 2)))
    calculated["empirical_rmse"] = g["signed_error"].apply(
        lambda x: np.sqrt(np.mean(x ** 2)))
    a = calculated["rms_standard_error"]
    b = calculated["baseline_rms_standard_error"]
    valid = (a > 0) & (b > 0)
    calculated["variance_reduction_ratio"] = (b.where(valid) / a.where(valid)) ** 2
    calculated["se_reduction_pct"] = 100 * (1 - a.where(valid) / b.where(valid))
    calculated["variance_time_efficiency"] = (
        calculated["variance_reduction_ratio"]
        * calculated["baseline_mean_runtime_seconds"]
        / calculated["mean_runtime_seconds"]
    )
    calculated["equivalent_plain_paths"] = (
        calculated.index.get_level_values("n_paths")
        * calculated["variance_reduction_ratio"]
    )
    calculated["coverage_rate"] = g["validation_status"].apply(
        lambda x: float(x.eq("PASS").mean())).where(calculated["analytical_price"].notna())
    for name, status in (("n_review", "REVIEW"), ("n_degenerate", "DEGENERATE"),
                         ("n_no_benchmark", "NO_ANALYTICAL_BENCHMARK")):
        calculated[name] = g["validation_status"].apply(lambda x: x.eq(status).sum())

    exported = s.set_index(GROUP).reindex(calculated.index)
    for column in calculated.columns:
        close(exported[column], calculated[column], f"Summary mismatch: {column}")
    diagnostic_fields = (
        "payoff_correlation", "control_beta", "control_correlation",
        "paired_price_difference", "paired_difference_se", "n_positive_payoffs",
        "proposal_exercise_probability", "theoretical_q_exercise_probability",
        "weighted_q_exercise_probability", "mean_likelihood_weight",
        "likelihood_weight_ess", "weighted_payoff_ess", "max_weighted_payoff_share",
    )
    for name in diagnostic_fields:
        close(exported[f"mean_{name}"], g[name].mean().reindex(calculated.index),
              f"Summary diagnostic mismatch: {name}")
    print("Cross-file aggregation, variance ratios and diagnostic summaries: PASS")


def validate_antithetic(joined, s):
    av = joined.loc[joined["method"].eq("antithetic")].copy()
    require((2 * av["n_independent_units"]).eq(av["n_paths"]).all(),
            "Independent pair count mismatch.")
    require(av["payoff_correlation"].between(-1, 1).all(),
            "Invalid payoff correlation.")
    require(av["paired_difference_reference"].eq("plain_equal_budget").all(),
            "Unexpected antithetic paired comparison.")
    close(av["paired_price_difference"], av["option_price"] - av["matched_price"],
          "Paired comparison mean does not reconcile to MC prices.")
    print("Antithetic independent pairs and paired pricing reconciliation: PASS")

    # Population relationship is approximate in finite samples. Do not force PASS.
    report = s.loc[s["method"].eq("antithetic") & s["n_paths"].eq(max(BUDGETS)),
                   ["contract_id", "mean_payoff_correlation",
                    "variance_reduction_ratio"]].copy()
    report["correlation_implied_vrr"] = 1 / (1 + report["mean_payoff_correlation"])
    print("\nAntithetic payoff correlation diagnostics (descriptive):")
    print(report.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


def validate_control(d):
    cv = d.loc[d["method"].eq("control_variate")].copy()
    require(cv["pilot_paths"].eq(cv["n_paths"] // 10).all(),
            "10% pilot budget mismatch.")
    require((cv["pilot_paths"] + cv["n_pricing_paths"]).eq(cv["n_paths"]).all(),
            "Total control variate budget mismatch.")
    require(cv["paired_difference_reference"].eq("plain_production_only").all(),
            "CV paired diagnostic must use production sample.")
    require(cv["control_correlation"].between(-1, 1).all(),
            "Invalid control correlation.")
    require(np.isfinite(cv["control_beta"]).all(), "Non-finite beta.")

    # With a common stock control, European call - put payoff equals
    # discounted terminal stock minus discounted strike. Pilot beta differs by 1.
    e = cv.loc[cv["contract_id"].str.startswith("european")]
    ix = ["n_paths", "random_seed"]
    call = e.loc[e["contract_id"].eq("european_call")].set_index(ix).sort_index()
    put = e.loc[e["contract_id"].eq("european_put")].set_index(ix).sort_index()
    require(call.index.equals(put.index), "Mismatched European CV experiments.")
    require(call["control_name"].eq("discounted_terminal_stock").all()
            and put["control_name"].eq("discounted_terminal_stock").all(),
            "European options do not use the same stock control.")
    close(call["control_expected_value"], put["control_expected_value"],
          "European stock control expectations differ.")
    close(call["control_beta"] - put["control_beta"], 1.,
          "European control-coefficient parity mismatch.")
    close(call["standard_error"], put["standard_error"],
          "European adjusted standard errors differ.")
    residual = (
        call["option_price"] - put["option_price"]
        - (call["analytical_price"] - put["analytical_price"])
    )
    close(residual, 0., "European control-variate put-call parity mismatch.")
    print("CV pilot budget, beta difference and exact adjusted put-call parity: PASS")
    print(f"Maximum European CV parity residual: {residual.abs().max():.3e}")

    report = cv.loc[cv["n_paths"].eq(max(BUDGETS))].groupby("contract_id").agg(
        mean_beta=("control_beta", "mean"),
        mean_control_correlation=("control_correlation", "mean"),
    )
    print("\nControl variate correlation diagnostics:")
    print(report.to_string(float_format=lambda x: f"{x:.6f}"))


def validate_importance(d, i):
    rare = d.loc[d["experiment"].eq("rare_event_direct")].copy()
    n = rare["n_paths"].to_numpy(dtype=float)
    p = rare["option_price"].to_numpy(dtype=float)
    se = rare["standard_error"].to_numpy(dtype=float)
    positive = rare["n_positive_payoffs"].to_numpy(dtype=float)
    close(rare["proposal_exercise_probability"], positive / n,
          "Proposal exercise frequency mismatch.")
    require(rare["likelihood_weight_ess"].gt(0).all()
            and (rare["likelihood_weight_ess"] <= n + 1e-8).all(),
            "Likelihood weight ESS out of bounds.")
    require(rare["mean_likelihood_weight"].gt(0).all(),
            "Likelihood weights must be positive.")
    require(rare["weighted_q_exercise_probability"].ge(0).all(),
            "Negative weighted exercise probability estimate.")
    require((rare["weighted_payoff_ess"] >= 0).all()
            and (rare["weighted_payoff_ess"] <= positive + 1e-8).all(),
            "Weighted payoff ESS exceeds positive payoff count.")

    # ESS = (sum w_i X_i)^2 / sum (w_i X_i)^2 .
    # Reconstruct it from sample mean and standard error, with ddof=1.
    denominator = p ** 2 + (n - 1) * se ** 2
    reconstructed = np.divide(n * p ** 2, denominator,
                              out=np.zeros_like(p), where=denominator > 0)
    close(rare["weighted_payoff_ess"], reconstructed, "Payoff ESS identity mismatch.")

    zero = rare.loc[rare["shift"].eq(0)]
    close(zero["mean_likelihood_weight"], 1., "Zero-shift weight mismatch.")
    close(zero["likelihood_weight_ess"], zero["n_paths"], "Zero-shift ESS mismatch.")
    close(zero["weighted_q_exercise_probability"], zero["proposal_exercise_probability"],
          "Zero-shift exercise probability mismatch.")
    print("IS likelihood weights, exercise frequency and payoff ESS identity: PASS")

    print("\nImportance sampling diagnostics at maximum path budget:")
    report = i.loc[i["n_paths"].eq(max(BUDGETS)), [
        "shift", "mean_mean_likelihood_weight", "mean_proposal_exercise_probability",
        "mean_weighted_q_exercise_probability",
        "mean_theoretical_q_exercise_probability", "mean_weighted_payoff_ess",
    ]]
    report = report.rename(columns={"mean_mean_likelihood_weight": "mean_likelihood_weight"})
    print(report.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


def main():
    print("=" * 76)
    print("SUPPLEMENTARY VARIANCE REDUCTION VALIDATION")
    print("=" * 76)
    d = pd.read_csv(RESULTS / "variance_reduction_results.csv")
    s = pd.read_csv(RESULTS / "variance_reduction_summary.csv")
    v = pd.read_csv(RESULTS / "variance_reduction_validation.csv")
    i = pd.read_csv(RESULTS / "importance_sampling_sensitivity.csv")

    print("\n[1/6] CSV EXPORT INTEGRITY")
    validate_csv_grid(d, s, v, i)
    print("\n[2/6] PRICING & EFFICIENCY RECONCILIATION")
    joined = validate_pricing_and_efficiency(d)
    print("\n[3/6] SUMMARY RECONCILIATION")
    validate_summary(d, s)
    print("\n[4/6] ANTITHETIC VARIATES")
    validate_antithetic(joined, s)
    print("\n[5/6] CONTROL VARIATES")
    validate_control(d)
    print("\n[6/6] IMPORTANCE SAMPLING")
    validate_importance(d, i)

    print("\nSTATISTICAL DIAGNOSTICS (NOT NUMERICAL FAILURES)")
    print(d["validation_status"].value_counts().to_string())
    print("=" * 76)
    print("ALL SUPPLEMENTARY VALIDATION CHECKS PASSED")
    print("=" * 76)


if __name__ == "__main__":
    main()
