
"""
Project 02: Option Pricing & Hedging Risk Simulation

Centralized configuration for option valuation, Monte Carlo
simulation, model validation, and dynamic delta hedging.

All rates and volatilities are expressed in annualized decimals.
"""

from pathlib import Path


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"
TESTS_DIR = PROJECT_DIR / "tests"


# --------------------------------------------------
# 2. Option contract parameters
# --------------------------------------------------

S0 = 100.0                  # Initial underlying asset price
K = 100.0                   # Strike price
T = 1.0                     # Time to maturity (years)


# --------------------------------------------------
# 3. Market assumptions
# --------------------------------------------------

RISK_FREE_RATE = 0.04       # Annualized risk-free rate
VOLATILITY = 0.20           # Annualized volatility
DIVIDEND_YIELD = 0.00       # Continuous dividend yield
PHYSICAL_DRIFT = 0.08       # Assumed physical-measure drift


# --------------------------------------------------
# 4. Monte Carlo simulation
# --------------------------------------------------

N_PATHS = 50_000
TRADING_DAYS = 252
N_STEPS = round(T * TRADING_DAYS)
DT = T / N_STEPS

RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95


# --------------------------------------------------
# 5. Model validation and convergence
# --------------------------------------------------

CONVERGENCE_PATHS = [
    1_000,
    5_000,
    10_000,
    25_000,
    50_000,
    100_000,
]

VALIDATION_SEEDS = [42, 123, 2024, 2025, 2026]


# --------------------------------------------------
# 6. Dynamic delta hedging
# --------------------------------------------------

HEDGE_OPTION_TYPE = "call"
OPTION_QUANTITY = 1

# Rebalancing intervals in trading days.
# None represents no hedge or initial-only hedge,
# depending on the selected strategy.

HEDGING_FREQUENCIES = {
    "Unhedged": None,
    "Static": None,
    "Monthly": 21,
    "Weekly": 5,
    "Daily": 1,
}

TRANSACTION_COST_BPS = 0

TRANSACTION_COST_SCENARIOS_BPS = [
    0, 5, 10, 25
]

RISK_CONFIDENCE_LEVELS = [0.95, 0.99]


# --------------------------------------------------
# 7. Sensitivity analysis
# --------------------------------------------------

SPOT_SCENARIOS = [
    70, 80, 90, 100, 110, 120, 130
]

VOLATILITY_SCENARIOS = [
    0.10, 0.20, 0.30, 0.40, 0.50
]

MATURITY_SCENARIOS = [
    1 / 12,
    3 / 12,
    6 / 12,
    1.0,
]

# Realized volatility scenarios for hedging model risk.
# Baseline hedge volatility remains at 20%.

REALIZED_VOLATILITY_SCENARIOS = [
    0.10, 0.15, 0.20, 0.25, 0.30
]
