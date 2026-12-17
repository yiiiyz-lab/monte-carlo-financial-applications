
"""
Project 02: Option Pricing & Hedging Risk Simulation

Black-Scholes analytical pricing and option Greeks.

Provides analytical benchmarks for Monte Carlo option
valuation, model validation, and dynamic delta hedging.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import (
    S0,
    K,
    T,
    RISK_FREE_RATE,
    VOLATILITY,
    DIVIDEND_YIELD,
    RESULTS_DIR,
)


# --------------------------------------------------
# 1. Black-Scholes intermediate parameters
# --------------------------------------------------

def calculate_d1_d2(S, K, T, r, sigma, q=0.0):
    """Calculate Black-Scholes d1 and d2."""

    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    if np.any(S <= 0) or np.any(K <= 0):
        raise ValueError("Spot and strike must be positive.")

    if np.any(T <= 0):
        raise ValueError("Time to maturity must be positive.")

    if np.any(sigma <= 0):
        raise ValueError("Volatility must be positive.")

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    return d1, d2


# --------------------------------------------------
# 2. European option pricing
# --------------------------------------------------

def black_scholes_price(
    S, K, T, r, sigma, q=0.0, option_type="call"
):
    """Calculate European call or put option prices."""

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)

    discounted_spot = np.asarray(S) * np.exp(-q * T)
    discounted_strike = np.asarray(K) * np.exp(-r * T)

    if option_type == "call":
        price = (
            discounted_spot * norm.cdf(d1)
            - discounted_strike * norm.cdf(d2)
        )

    elif option_type == "put":
        price = (
            discounted_strike * norm.cdf(-d2)
            - discounted_spot * norm.cdf(-d1)
        )

    else:
        raise ValueError("option_type must be 'call' or 'put'.")

    return price


# --------------------------------------------------
# 3. Delta
# --------------------------------------------------

def black_scholes_delta(
    S, K, T, r, sigma, q=0.0, option_type="call"
):
    """Calculate option delta."""

    d1, _ = calculate_d1_d2(S, K, T, r, sigma, q)

    if option_type == "call":
        delta = np.exp(-q * T) * norm.cdf(d1)

    elif option_type == "put":
        delta = np.exp(-q * T) * (norm.cdf(d1) - 1)

    else:
        raise ValueError("option_type must be 'call' or 'put'.")

    return delta


# --------------------------------------------------
# 4. Gamma
# --------------------------------------------------

def black_scholes_gamma(S, K, T, r, sigma, q=0.0):
    """Calculate option gamma."""

    d1, _ = calculate_d1_d2(S, K, T, r, sigma, q)

    gamma = (
        np.exp(-q * T) * norm.pdf(d1)
        / (np.asarray(S) * sigma * np.sqrt(T))
    )

    return gamma


# --------------------------------------------------
# 5. Vega
# --------------------------------------------------

def black_scholes_vega(S, K, T, r, sigma, q=0.0):
    """Calculate vega per unit change in volatility."""

    d1, _ = calculate_d1_d2(S, K, T, r, sigma, q)

    vega = (
        np.asarray(S)
        * np.exp(-q * T)
        * norm.pdf(d1)
        * np.sqrt(T)
    )

    return vega


# --------------------------------------------------
# 6. Put-call parity validation
# --------------------------------------------------

def put_call_parity_residual(S, K, T, r, sigma, q=0.0):
    """Calculate the residual of European put-call parity."""

    call_price = black_scholes_price(
        S, K, T, r, sigma, q, option_type="call"
    )

    put_price = black_scholes_price(
        S, K, T, r, sigma, q, option_type="put"
    )

    theoretical_difference = (
        np.asarray(S) * np.exp(-q * T)
        - np.asarray(K) * np.exp(-r * T)
    )

    residual = (
        call_price - put_price - theoretical_difference
    )

    return residual


# --------------------------------------------------
# 7. Baseline analytical results
# --------------------------------------------------

def main():

    r = RISK_FREE_RATE
    sigma = VOLATILITY
    q = DIVIDEND_YIELD

    call_price = black_scholes_price(
        S0, K, T, r, sigma, q, option_type="call"
    )

    put_price = black_scholes_price(
        S0, K, T, r, sigma, q, option_type="put"
    )

    call_delta = black_scholes_delta(
        S0, K, T, r, sigma, q, option_type="call"
    )

    put_delta = black_scholes_delta(
        S0, K, T, r, sigma, q, option_type="put"
    )

    gamma = black_scholes_gamma(
        S0, K, T, r, sigma, q
    )

    vega = black_scholes_vega(
        S0, K, T, r, sigma, q
    )

    parity_residual = put_call_parity_residual(
        S0, K, T, r, sigma, q
    )

    parity_passed = np.allclose(
        parity_residual, 0.0, atol=1e-10, rtol=0.0
    )

    print("\n" + "=" * 60)
    print("BLACK-SCHOLES ANALYTICAL PRICING")
    print("=" * 60)

    print("\nBaseline Parameters")
    print("-" * 60)
    print(f"Spot Price:              ${S0:.2f}")
    print(f"Strike Price:            ${K:.2f}")
    print(f"Time to Maturity:         {T:.2f} years")
    print(f"Risk-free Rate:           {r:.2%}")
    print(f"Annualized Volatility:    {sigma:.2%}")
    print(f"Dividend Yield:           {q:.2%}")

    print("\nAnalytical Option Prices")
    print("-" * 60)
    print(f"European Call:           ${call_price:.6f}")
    print(f"European Put:            ${put_price:.6f}")

    print("\nOption Greeks")
    print("-" * 60)
    print(f"Call Delta:               {call_delta:.6f}")
    print(f"Put Delta:                {put_delta:.6f}")
    print(f"Gamma:                    {gamma:.6f}")
    print(f"Vega (per unit):          {vega:.6f}")
    print(f"Vega (per vol point):     {vega / 100:.6f}")

    print("\nPut-Call Parity Validation")
    print("-" * 60)
    print(f"Parity Residual:          {parity_residual:.2e}")
    print(f"Validation Status:        {'PASS' if parity_passed else 'FAIL'}")

    print("=" * 60)

    # --------------------------------------------------
    # Export baseline analytical results
    # --------------------------------------------------

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame({
        "option_type": ["Call", "Put"],
        "spot_price": [S0, S0],
        "strike_price": [K, K],
        "maturity_years": [T, T],
        "risk_free_rate": [r, r],
        "volatility": [sigma, sigma],
        "dividend_yield": [q, q],
        "option_price": [call_price, put_price],
        "delta": [call_delta, put_delta],
        "gamma": [gamma, gamma],
        "vega_per_unit": [vega, vega],
        "vega_per_vol_point": [vega / 100, vega / 100],
        "parity_residual": [parity_residual, parity_residual],
        "parity_validation": [
            "PASS" if parity_passed else "FAIL"
        ] * 2,
    })

    output_path = RESULTS_DIR / "black_scholes_baseline.csv"

    results.to_csv(
        output_path,
        index=False,
        float_format="%.10f",
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
