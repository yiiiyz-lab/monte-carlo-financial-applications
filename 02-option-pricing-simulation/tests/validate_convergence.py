
"""
CSV integrity validation for Monte Carlo convergence analysis.
"""

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"


def main():

    r = pd.read_csv(
        RESULTS_DIR / "convergence_results.csv"
    )

    s = pd.read_csv(
        RESULTS_DIR / "convergence_summary.csv"
    )

    c = pd.read_csv(
        RESULTS_DIR / "convergence_rate_estimates.csv"
    )

    # 1. CSV dimensions
    assert r.shape == (150, 42)
    assert s.shape == (30, 41)
    assert c.shape == (15, 14)

    print("CSV dimensions: PASS")

    # 2. Unique record keys
    assert not r.duplicated(
        ["contract_id", "n_paths", "random_seed"]
    ).any()

    assert not s.duplicated(
        ["contract_id", "n_paths"]
    ).any()

    assert not c.duplicated(
        ["contract_id", "metric"]
    ).any()

    print("Unique record keys: PASS")

    # 3. Rare-event diagnostics
    assert r["all_zero_payoffs"].sum() == 1

    assert (
        r["validation_status"] == "DEGENERATE"
    ).sum() == 1

    print("Rare-event diagnostics: PASS")

    # 4. Regression completeness
    assert (
        c["regression_status"] == "ESTIMATED"
    ).all()

    print("Convergence regression completeness: PASS")

    print("\nAll CSV integrity checks passed.")


if __name__ == "__main__":
    main()
