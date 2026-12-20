
"""
Project 02: Option Pricing & Hedging Risk Simulation

Research visualizations for analytical option pricing,
Monte Carlo valuation, model validation, and hedging risk.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import lognorm
from scipy.stats import gaussian_kde

from config import (
    S0,
    K,
    T,
    RISK_FREE_RATE,
    VOLATILITY,
    DIVIDEND_YIELD,
    SPOT_SCENARIOS,
    VOLATILITY_SCENARIOS,
    MATURITY_SCENARIOS,
    FIGURES_DIR,
    PHYSICAL_DRIFT,
    N_PATHS,
    N_STEPS,
    RANDOM_SEED,
    TRADING_DAYS,
    RESULTS_DIR,
)

from black_scholes import (
    black_scholes_price,
    black_scholes_delta,
    black_scholes_gamma,
    black_scholes_vega,
)

from gbm_simulation import simulate_gbm_paths

from asian_option_pricing import (
    calculate_average_prices,
)

# --------------------------------------------------
# 1. Visualization style
# --------------------------------------------------

BG = "#101A2B"
PANEL = "#152236"
TEXT = "#E5EAF2"
MUTED = "#A9B6C9"
GRID = "#344358"

BLUE = "#648FB5"
GOLD = "#C2A36B"
TERRACOTTA = "#B96954"
TEAL = "#91B5A8"

MATURITY_COLORS = [
    GOLD,
    TERRACOTTA,
    TEAL,
    BLUE,
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "text.parse_math": False,
    "grid.color": GRID,
    "grid.alpha": 0.45,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.facecolor": BG,
})

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Shared visualization utilities
# --------------------------------------------------

def style_axis(ax):
    """Apply consistent styling to a 2D research axis."""

    ax.set_axisbelow(True)
    ax.grid(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)

    ax.tick_params(
        axis="both",
        labelsize=9,
        length=0,
    )


def save_figure(fig, filename):
    """Save a research figure and close the canvas."""

    output_path = FIGURES_DIR / filename

    fig.savefig(
        output_path,
        dpi=220,
        facecolor=BG,
    )

    plt.close(fig)

    print(f"Figure saved: {output_path.name}")


# --------------------------------------------------
# 3. Figure 04: Option price sensitivity surface
# --------------------------------------------------

def plot_option_price_surface():

    spot_range = np.linspace(
        min(SPOT_SCENARIOS),
        max(SPOT_SCENARIOS),
        100,
    )

    volatility_range = np.linspace(
        min(VOLATILITY_SCENARIOS),
        max(VOLATILITY_SCENARIOS),
        100,
    )

    spot_grid, volatility_grid = np.meshgrid(
        spot_range,
        volatility_range,
    )

    call_prices = black_scholes_price(
        spot_grid,
        K,
        T,
        RISK_FREE_RATE,
        volatility_grid,
        DIVIDEND_YIELD,
        option_type="call",
    )

    baseline_price = black_scholes_price(
        S0,
        K,
        T,
        RISK_FREE_RATE,
        VOLATILITY,
        DIVIDEND_YIELD,
        option_type="call",
    )

    surface_cmap = LinearSegmentedColormap.from_list(
        "institutional_surface",
        [
            "#263D58",
            "#42627E",
            "#648FB5",
            "#9BADA9",
            "#C2A36B",
            "#DCC69B",
        ],
        N=256,
    )

    fig = plt.figure(figsize=(9, 7))

    ax = fig.add_subplot(
        111,
        projection="3d",
        computed_zorder=False,
    )

    ax.set_facecolor(BG)

    surface = ax.plot_surface(
        spot_grid,
        volatility_grid,
        call_prices,
        cmap=surface_cmap,
        linewidth=0,
        antialiased=True,
        alpha=0.96,
        rcount=60,
        ccount=60,
    )

    # Baseline analytical price
    ax.scatter(
        S0,
        VOLATILITY,
        baseline_price,
        color="#FFFFFF",
        edgecolor=BG,
        linewidth=1.2,
        s=65,
        depthshade=False,
        zorder=10,
    )

    ax.text(
        S0,
        VOLATILITY,
        baseline_price + 2.0,
        f"${baseline_price:.2f}",
        color="#FFFFFF",
        fontsize=9,
        fontweight="bold",
        zorder=11,
    )

    # Projection angle
    ax.view_init(
        elev=27,
        azim=-125,
    )

    ax.set_xlabel(
        "Underlying Price ($)",
        labelpad=10,
    )

    ax.set_ylabel(
        "Annualized Volatility",
        labelpad=10,
    )

    ax.set_zlabel(
        "Call Price ($)",
        labelpad=10,
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.set_xticks(SPOT_SCENARIOS)
    ax.set_yticks(VOLATILITY_SCENARIOS)

    ax.tick_params(
        colors=MUTED,
        labelsize=8,
    )

    # Dark 3D axis panes
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:

        axis.pane.set_facecolor(PANEL)
        axis.pane.set_edgecolor(GRID)
        axis.pane.set_alpha(0.65)

    # Figure title and subtitle
    fig.text(
        0.08,
        0.94,
        "European Call Price Sensitivity",
        fontsize=18,
        fontweight="bold",
        color=TEXT,
    )

    fig.text(
        0.08,
        0.895,
        (
            f"Black-Scholes valuation | "
            f"Strike = ${K:.0f} | "
            f"Maturity = {T:g} year | "
            f"Risk-free rate = {RISK_FREE_RATE:.0%}"
        ),
        fontsize=10,
        color=MUTED,
    )

    # Colorbar
    cbar = fig.colorbar(
        surface,
        ax=ax,
        shrink=0.62,
        aspect=25,
        pad=0.10,
    )

    cbar.set_label(
        "Call Price ($)",
        color=MUTED,
        fontsize=9,
    )

    cbar.ax.tick_params(
        colors=MUTED,
        labelsize=8,
        length=0,
    )

    cbar.outline.set_visible(False)

    # Footer
    fig.text(
        0.08,
        0.035,
        (
            f"Baseline: S = ${S0:.0f}, "
            f"volatility = {VOLATILITY:.0%}, "
            f"call price = ${baseline_price:.4f}"
            " | Model-based valuation"
        ),
        fontsize=8,
        color=MUTED,
    )

    fig.subplots_adjust(
        left=0.04,
        right=0.94,
        top=0.86,
        bottom=0.10,
    )

    save_figure(
        fig,
        "04_option_price_surface.png",
    )


# --------------------------------------------------
# 4. Figure 07: Option Greeks sensitivity profiles
# --------------------------------------------------

def plot_option_greeks_profiles():

    spot_range = np.linspace(
        min(SPOT_SCENARIOS),
        max(SPOT_SCENARIOS),
        300,
    )

    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(8.5, 9),
        sharex=True,
    )

    for maturity, color in zip(
        MATURITY_SCENARIOS,
        MATURITY_COLORS,
    ):

        months = round(maturity * 12)

        if months == 1:
            label = "1 Month"
        elif months == 12:
            label = "1 Year"
        else:
            label = f"{months} Months"

        delta = black_scholes_delta(
            spot_range,
            K,
            maturity,
            RISK_FREE_RATE,
            VOLATILITY,
            DIVIDEND_YIELD,
            option_type="call",
        )

        gamma = black_scholes_gamma(
            spot_range,
            K,
            maturity,
            RISK_FREE_RATE,
            VOLATILITY,
            DIVIDEND_YIELD,
        )

        vega = black_scholes_vega(
            spot_range,
            K,
            maturity,
            RISK_FREE_RATE,
            VOLATILITY,
            DIVIDEND_YIELD,
        ) / 100

        axes[0].plot(
            spot_range,
            delta,
            color=color,
            linewidth=1.8,
            label=label,
        )

        axes[1].plot(
            spot_range,
            gamma,
            color=color,
            linewidth=1.8,
        )

        axes[2].plot(
            spot_range,
            vega,
            color=color,
            linewidth=1.8,
        )

    # Panel labels
    panel_titles = [
        "A. Delta — Directional Risk",
        "B. Gamma — Nonlinear Risk",
        "C. Vega — Volatility Risk",
    ]

    y_labels = [
        "Delta",
        "Gamma",
        "Vega ($ / vol point)",
    ]

    for ax, title, ylabel in zip(
        axes,
        panel_titles,
        y_labels,
    ):

        style_axis(ax)

        ax.set_title(
            title,
            loc="left",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )

        ax.set_ylabel(
            ylabel,
            fontsize=9,
        )

        # At-the-money reference
        ax.axvline(
            K,
            color=MUTED,
            linestyle="--",
            linewidth=0.9,
            alpha=0.65,
        )

        ax.set_xlim(
            spot_range.min(),
            spot_range.max(),
        )

        ax.set_ylim(bottom=0)

    axes[0].set_ylim(0, 1.05)

    axes[2].set_xlabel(
        "Underlying Asset Price ($)",
        fontsize=10,
        labelpad=10,
    )

    axes[2].set_xticks(SPOT_SCENARIOS)

    # Figure title
    fig.text(
        0.12,
        0.955,
        "Option Greeks Sensitivity Profiles",
        fontsize=18,
        fontweight="bold",
        color=TEXT,
    )

    fig.text(
        0.12,
        0.92,
        (
            f"European call | Strike = ${K:.0f} | "
            f"Volatility = {VOLATILITY:.0%} | "
            f"Risk-free rate = {RISK_FREE_RATE:.0%}"
        ),
        fontsize=10,
        color=MUTED,
    )

    # Shared maturity legend
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.90),
        ncol=4,
        fontsize=9,
        labelcolor=MUTED,
        handlelength=2.5,
        columnspacing=2.0,
    )

    # Footer
    fig.text(
        0.12,
        0.035,
        (
            "Source: Black-Scholes analytical Greeks | "
            "Dashed line indicates ATM (S = K)"
        ),
        fontsize=8,
        color=MUTED,
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.94,
        top=0.83,
        bottom=0.10,
        hspace=0.40,
    )

    save_figure(
        fig,
        "07_option_greeks_profiles.png",
    )


# --------------------------------------------------
# 5. Shared GBM visualization data
# --------------------------------------------------

def prepare_gbm_visualization_data():
    """
    Generate shared simulation data for GBM figures.

    Full price matrices are used to calculate empirical
    percentile envelopes and terminal distributions.

    Only the data required for visualization are retained
    to reduce memory consumption.
    """

    measures = {
        "Risk-neutral (Q)": {
            "drift": RISK_FREE_RATE - DIVIDEND_YIELD,
            "color": BLUE,
        },
        "Physical (P)": {
            "drift": PHYSICAL_DRIFT - DIVIDEND_YIELD,
            "color": GOLD,
        },
    }

    # Select the same path indices under both measures
    sample_rng = np.random.default_rng(RANDOM_SEED)

    sample_indices = sample_rng.choice(
        N_PATHS,
        size=min(200, N_PATHS),
        replace=False,
    )

    visualization_data = {}

    for measure, settings in measures.items():

        drift = settings["drift"]

        time_grid, paths = simulate_gbm_paths(
            S0=S0,
            T=T,
            drift=drift,
            sigma=VOLATILITY,
            n_paths=N_PATHS,
            n_steps=N_STEPS,
            seed=RANDOM_SEED,
        )

        # Empirical pointwise percentile envelope
        p05, p95 = np.percentile(
            paths,
            [5, 95],
            axis=0,
        )

        # Analytical expected asset price
        theoretical_mean = S0 * np.exp(
            drift * time_grid
        )

        visualization_data[measure] = {
            "drift": drift,
            "color": settings["color"],
            "time_grid": time_grid,
            "sample_paths": paths[sample_indices].copy(),
            "terminal_prices": paths[:, -1].copy(),
            "p05": p05,
            "p95": p95,
            "theoretical_mean": theoretical_mean,
        }

        # Release the full simulation matrix
        del paths

    return visualization_data


# --------------------------------------------------
# 6. Figure 01: GBM simulated asset price paths
# --------------------------------------------------

def plot_gbm_price_paths(visualization_data):
    """
    Compare simulated asset price dynamics under
    risk-neutral and physical probability measures.
    """

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(9, 8),
        sharex=True,
        sharey=True,
    )

    panel_labels = ["A", "B"]

    # Shared axis limits across both measures
    y_min = min(
        data["sample_paths"].min()
        for data in visualization_data.values()
    )

    y_max = max(
        data["sample_paths"].max()
        for data in visualization_data.values()
    )

    y_min = min(
        y_min,
        min(
            data["p05"].min()
            for data in visualization_data.values()
        ),
    )

    y_max = max(
        y_max,
        max(
            data["p95"].max()
            for data in visualization_data.values()
        ),
    )

    y_padding = 0.04 * (y_max - y_min)

    for ax, panel, (measure, data) in zip(
        axes,
        panel_labels,
        visualization_data.items(),
    ):

        color = data["color"]

        trading_days = (
            data["time_grid"] * TRADING_DAYS
        )

        # Empirical 90% pointwise price envelope
        ax.fill_between(
            trading_days,
            data["p05"],
            data["p95"],
            color=color,
            alpha=0.18,
            label="90% pointwise empirical envelope",
            zorder=1,
        )

        # Sampled simulation paths
        ax.plot(
            trading_days,
            data["sample_paths"].T,
            color=color,
            linewidth=0.45,
            alpha=0.13,
            zorder=2,
        )

        # Percentile boundaries
        ax.plot(
            trading_days,
            data["p05"],
            color=color,
            linestyle="--",
            linewidth=1.0,
            alpha=0.9,
            zorder=3,
        )

        ax.plot(
            trading_days,
            data["p95"],
            color=color,
            linestyle="--",
            linewidth=1.0,
            alpha=0.9,
            zorder=3,
        )

        # Initial price reference
        ax.axhline(
            S0,
            color=MUTED,
            linestyle=":",
            linewidth=0.9,
            alpha=0.6,
        )

        # Theoretical expected asset price
        ax.plot(
            trading_days,
            data["theoretical_mean"],
            color=TEXT,
            linewidth=2.0,
            label="Theoretical mean",
            zorder=4,
        )

        # Terminal expected price marker
        terminal_mean = data["theoretical_mean"][-1]

        ax.scatter(
            trading_days[-1],
            terminal_mean,
            color=TEXT,
            s=22,
            zorder=5,
        )

        ax.annotate(
            f"${terminal_mean:.2f}",
            xy=(
                trading_days[-1],
                terminal_mean,
            ),
            xytext=(-8, 10),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=TEXT,
            fontweight="bold",
        )

        style_axis(ax)

        ax.set_title(
            f"{panel}. {measure} | "
            f"Drift = {data['drift']:.0%}",
            loc="left",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )

        ax.set_ylabel(
            "Asset Price ($)",
            fontsize=10,
        )

        ax.set_ylim(
            max(0, y_min - y_padding),
            y_max + y_padding,
        )

        ax.set_xlim(
            0,
            trading_days[-1] * 1.02,
        )

        ax.legend(
            loc="upper left",
            fontsize=8,
            labelcolor=MUTED,
            handlelength=2.5,
        )

    axes[-1].set_xlabel(
        "Trading Days",
        fontsize=10,
        labelpad=10,
    )

    axes[-1].set_xticks(
        np.linspace(
            0,
            T * TRADING_DAYS,
            5,
        )
    )

    # Figure title
    fig.text(
        0.12,
        0.95,
        "GBM Simulated Asset Price Paths",
        fontsize=18,
        fontweight="bold",
        color=TEXT,
    )

    fig.text(
        0.12,
        0.915,
        (
            f"{N_PATHS:,} paths per measure | "
            f"Initial spot = ${S0:.0f} | "
            f"Volatility = {VOLATILITY:.0%} | "
            f"Horizon = {T:g} year"
        ),
        fontsize=10,
        color=MUTED,
    )

    # Footer
    fig.text(
        0.12,
        0.035,
        (
            f"{min(200, N_PATHS)} sampled paths per panel | "
            "Envelope calculated from all simulated paths"
        ),
        fontsize=8,
        color=MUTED,
    )

    fig.text(
        0.12,
        0.018,
        (
            "Common random numbers are used across "
            "both probability measures."
        ),
        fontsize=8,
        color=MUTED,
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.95,
        top=0.86,
        bottom=0.11,
        hspace=0.30,
    )

    save_figure(
        fig,
        "01_gbm_price_paths.png",
    )

# --------------------------------------------------
# 7. Figure 02: Terminal price distribution
# --------------------------------------------------

def plot_terminal_price_distribution(visualization_data):
    """
    Compare simulated terminal asset price distributions
    with theoretical GBM lognormal densities.
    """

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(9, 8),
        sharex=True,
        sharey=True,
    )

    panel_labels = ["A", "B"]

    # Common histogram bins and x-axis range
    all_terminal_prices = np.concatenate([
        data["terminal_prices"]
        for data in visualization_data.values()
    ])

    x_min = all_terminal_prices.min()
    x_max = all_terminal_prices.max()

    bins = np.linspace(
        x_min,
        x_max,
        81,
    )

    price_grid = np.linspace(
        x_min,
        x_max,
        500,
    )

    for ax, panel, (measure, data) in zip(
        axes,
        panel_labels,
        visualization_data.items(),
    ):

        terminal_prices = data["terminal_prices"]
        drift = data["drift"]
        color = data["color"]

        # Theoretical lognormal parameters
        log_std = VOLATILITY * np.sqrt(T)

        log_mean = (
            np.log(S0)
            + (drift - 0.5 * VOLATILITY**2) * T
        )

        theoretical_pdf = lognorm.pdf(
            price_grid,
            s=log_std,
            scale=np.exp(log_mean),
        )

        simulated_mean = np.mean(
            terminal_prices
        )

        theoretical_mean = S0 * np.exp(
            drift * T
        )

        probability_of_loss = np.mean(
            terminal_prices < S0
        )

        relative_mean_error = (
            simulated_mean / theoretical_mean - 1
        )

        # Simulated probability density
        ax.hist(
            terminal_prices,
            bins=bins,
            density=True,
            color=color,
            alpha=0.70,
            edgecolor=PANEL,
            linewidth=0.35,
            label="Simulated density",
        )

        # Theoretical lognormal PDF
        ax.plot(
            price_grid,
            theoretical_pdf,
            color=TEXT,
            linewidth=2.0,
            label="Theoretical lognormal PDF",
            zorder=3,
        )

        # Simulated mean reference
        ax.axvline(
            simulated_mean,
            color=TEAL,
            linestyle="--",
            linewidth=1.4,
            label="Simulated mean",
            zorder=4,
        )

        # Initial spot reference
        ax.axvline(
            S0,
            color=TERRACOTTA,
            linestyle=":",
            linewidth=1.5,
            label="Initial spot",
            zorder=4,
        )

        # Summary statistics
        statistics_text = (
            f"Simulated mean: ${simulated_mean:.2f}\n"
            f"Theoretical mean: ${theoretical_mean:.2f}\n"
            f"Relative mean error: "
            f"{relative_mean_error:+.4%}\n"
            f"P(terminal price < initial spot): "
            f"{probability_of_loss:.2%}"
        )

        ax.text(
            0.98,
            0.94,
            statistics_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=MUTED,
            linespacing=1.6,
            bbox={
                "facecolor": BG,
                "edgecolor": GRID,
                "boxstyle": "round,pad=0.5",
                "alpha": 0.9,
            },
        )

        style_axis(ax)

        ax.set_title(
            f"{panel}. {measure} | "
            f"Drift = {drift:.0%}",
            loc="left",
            fontsize=11,
            fontweight="bold",
            pad=10,
        )

        ax.set_ylabel(
            "Probability Density",
            fontsize=10,
        )

        ax.set_ylim(bottom=0)

        ax.set_xlim(
            x_min,
            x_max,
        )

    axes[-1].set_xlabel(
        "Terminal Asset Price ($)",
        fontsize=10,
        labelpad=10,
    )

    # Figure title
    fig.text(
        0.12,
        0.955,
        "Terminal Asset Price Distribution",
        fontsize=18,
        fontweight="bold",
        color=TEXT,
    )

    fig.text(
        0.12,
        0.92,
        (
            "Monte Carlo simulation vs. theoretical "
            f"lognormal density | {N_PATHS:,} paths per measure"
        ),
        fontsize=10,
        color=MUTED,
    )

    # Shared legend
    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    from matplotlib.patches import Patch

    handles[0] = Patch(
        facecolor=MUTED,
        edgecolor="none",
        alpha=0.7,
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.895),
        ncol=4,
        fontsize=8,
        labelcolor=MUTED,
        handlelength=2.0,
        columnspacing=1.5,
    )

    # Footer
    fig.text(
        0.12,
        0.035,
        (
            f"Initial spot = ${S0:.0f} | "
            f"Volatility = {VOLATILITY:.0%} | "
            f"Horizon = {T:g} year | "
            "Common random numbers"
        ),
        fontsize=8,
        color=MUTED,
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.95,
        top=0.82,
        bottom=0.13,
        hspace=0.32,
    )

    save_figure(
        fig,
        "02_terminal_price_distribution.png",
    )

# --------------------------------------------------
# 8. European option pricing and statistical validation
# --------------------------------------------------

def plot_european_option_pricing():
    """
    Visualize European Monte Carlo pricing accuracy,
    standardized estimation errors, and the impact
    of payoff dependence on statistical uncertainty.
    """

    # --------------------------------------------------
    # 1) Load exported research results
    # --------------------------------------------------

    pricing = pd.read_csv(
        RESULTS_DIR / "european_option_pricing.csv"
    ).set_index("option_type")

    validation = pd.read_csv(
        RESULTS_DIR / "european_pricing_validation.csv"
    )

    parity = pd.read_csv(
        RESULTS_DIR / "european_put_call_parity.csv"
    ).iloc[0]

    call = pricing.loc["call"]
    put = pricing.loc["put"]

    confidence = call["confidence_level"]

    # --------------------------------------------------
    # 2) Create figure layout
    # --------------------------------------------------

    fig = plt.figure(figsize=(9, 9.5))

    gs = fig.add_gridspec(
        nrows=3,
        ncols=2,
        height_ratios=[1.0, 1.35, 1.25],
        hspace=0.90,
        wspace=0.28,
    )

    ax_call = fig.add_subplot(gs[0, 0])
    ax_put = fig.add_subplot(gs[0, 1])
    ax_z = fig.add_subplot(gs[1, :])
    ax_se = fig.add_subplot(gs[2, :])

    fig.subplots_adjust(
        left=0.26,
        right=0.94,
        top=0.865,
        bottom=0.12,
    )

    # --------------------------------------------------
    # 3) Figure title and subtitle
    # --------------------------------------------------

    fig.text(
        0.06, 0.955,
        "European Option Pricing",
        fontsize=23,
        fontweight="bold",
        color=TEXT,
    )

    # --------------------------------------------------
    # 4) Panel A: Pricing estimates and confidence intervals
    # --------------------------------------------------

    for ax, result, label, color in [
        (ax_call, call, "European Call", BLUE),
        (ax_put, put, "European Put", GOLD),
    ]:

        mc_price = result["option_price"]
        bs_price = result["black_scholes_price"]

        ci_lower = result["ci_lower"]
        ci_upper = result["ci_upper"]

        ci_width = ci_upper - ci_lower

        error_lower = mc_price - ci_lower
        error_upper = ci_upper - mc_price

        style_axis(ax)

        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)

        # Analytical benchmark

        ax.axvline(
            bs_price,
            color=TEXT,
            linestyle="--",
            linewidth=1.3,
            alpha=0.85,
            zorder=2,
        )

        # Monte Carlo estimate and confidence interval

        ax.errorbar(
            mc_price,
            0.5,
            xerr=[[error_lower], [error_upper]],
            fmt="o",
            color=color,
            ecolor=color,
            markersize=7,
            elinewidth=2.5,
            capsize=5,
            capthick=1.5,
            zorder=4,
        )

        ax.set_xlim(
            min(ci_lower, bs_price) - ci_width * 0.22,
            max(ci_upper, bs_price) + ci_width * 0.22,
        )

        ax.set_ylim(0, 1)

        ax.set_yticks([])

        ax.spines["left"].set_visible(False)

        ax.set_title(
            label,
            loc="left",
            fontsize=10,
            color=color,
            pad=10,
            fontweight="bold",
        )

        ax.set_xlabel(
            "Option price ($)",
            fontsize=9,
        )

        # Pricing annotations

        ax.text(
            0.04, 0.91,
            f"MC: ${mc_price:.4f}",
            transform=ax.transAxes,
            fontsize=9,
            color=color,
            va="top",
        )

        ax.text(
            0.04, 0.78,
            f"BS: ${bs_price:.4f}",
            transform=ax.transAxes,
            fontsize=9,
            color=TEXT,
            va="top",
        )

    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D(
            [0], [0],
            color=MUTED,
            marker="o",
            linewidth=2,
            markersize=5,
            label=f"MC estimate & {confidence:.0%} CI",
        ),
        Line2D(
            [0], [0],
            color=TEXT,
            linestyle="--",
            linewidth=1.3,
            label="Black-Scholes benchmark",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(
            0.60,
            ax_call.get_position().y0 - 0.045,
        ),
        ncol=2,
        fontsize=9,
        labelcolor=MUTED,
        frameon=False,
    )

    # --------------------------------------------------
    # 5) Panel B: Standardized estimation errors
    # --------------------------------------------------

    statistical = validation.loc[
        validation["category"] == "STATISTICAL"
    ]

    check_specs = [
        ("Option Pricing", "call", "Call pricing", BLUE),
        ("Option Pricing", "put", "Put pricing", GOLD),
        (
            "Exercise Probability",
            "call",
            "Call ITM probability",
            BLUE,
        ),
        (
            "Exercise Probability",
            "put",
            "Put ITM probability",
            GOLD,
        ),
        (
            "Put-call Parity",
            "call-put",
            "Put-call parity",
            TEAL,
        ),
    ]

    labels = []
    z_scores = []
    colors = []
    tolerances = []

    for check, option, label, color in check_specs:

        row = statistical.loc[
            (statistical["validation_check"] == check)
            & (statistical["option_type"] == option)
        ].iloc[0]

        labels.append(label)
        z_scores.append(row["observed_value"])
        colors.append(color)
        tolerances.append(row["tolerance"])

    z_scores = np.asarray(z_scores, dtype=float)

    if not np.all(np.isfinite(z_scores)):
        raise ValueError(
            "Non-finite statistical validation scores."
        )

    np.testing.assert_allclose(
        tolerances,
        tolerances[0],
    )

    z_critical = float(tolerances[0])

    y_positions = np.arange(len(labels))

    style_axis(ax_z)

    ax_z.set_axisbelow(True)
    ax_z.grid(axis="y", visible=False)

    # Statistical acceptance region

    ax_z.axvspan(
        -z_critical,
        z_critical,
        color=TEAL,
        alpha=0.09,
        zorder=0,
    )

    for boundary in [-z_critical, z_critical]:

        ax_z.axvline(
            boundary,
            color=TEAL,
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
        )

    ax_z.axvline(
        0,
        color=MUTED,
        linewidth=1,
        alpha=0.65,
    )

    # Standardized errors

    for y, z, color in zip(
        y_positions,
        z_scores,
        colors,
    ):

        ax_z.hlines(
            y,
            min(0, z),
            max(0, z),
            color=color,
            linewidth=2,
            alpha=0.65,
        )

        ax_z.scatter(
            z,
            y,
            s=45,
            color=color,
            zorder=4,
        )

        ax_z.annotate(
            f"{z:+.3f}",
            xy=(z, y),
            xytext=(-9 if z < 0 else 9, 0),
            textcoords="offset points",
            ha="right" if z < 0 else "left",
            va="center",
            fontsize=9,
            color=TEXT,
        )

    ax_z.set_yticks(y_positions)
    ax_z.set_yticklabels(labels)
    ax_z.invert_yaxis()

    z_limit = max(
        2.6,
        z_critical * 1.25,
        np.max(np.abs(z_scores)) + 0.5,
    )

    ax_z.set_xlim(-z_limit, z_limit)

    ax_z.set_xlabel("Z-score")

    # --------------------------------------------------
    # 6) Panel C: Payoff dependence and standard errors
    # --------------------------------------------------

    se_labels = [
        "Paired estimation",
        "Independence assumption",
        "Covariance-adjusted",
    ]

    se_values = [
        parity["paired_standard_error"],
        parity["independence_standard_error"],
        parity["covariance_adjusted_standard_error"],
    ]

    se_colors = [
        BLUE,
        TERRACOTTA,
        TEAL,
    ]

    style_axis(ax_se)

    ax_se.set_axisbelow(True)
    ax_se.grid(axis="y", visible=False)

    bars = ax_se.barh(
        se_labels,
        se_values,
        color=se_colors,
        height=0.48,
        alpha=0.95,
        zorder=3,
    )

    ax_se.invert_yaxis()

    max_se = max(se_values)

    ax_se.set_xlim(
        0,
        max_se * 1.32,
    )

    for bar, value in zip(bars, se_values):

        ax_se.text(
            value + max_se * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"${value:.6f}",
            va="center",
            fontsize=9,
            color=TEXT,
        )

    ax_se.set_xlabel(
        "Standard error ($)"
    )

    # Align panel titles

    panel_titles = [
        (ax_call, "A. Pricing Accuracy", 0.045),
        (ax_z, "B. Standardized Estimation Errors", 0.020),
        (ax_se, "C. Payoff Dependence", 0.020),
    ]

    for ax, title, offset in panel_titles:

        fig.text(
            0.06,
            ax.get_position().y1 + offset,
            title,
            fontsize=12,
            fontweight="bold",
            color=TEXT,
            ha="left",
            va="bottom",
        )

    # --------------------------------------------------
    # 7) Figure footer
    # --------------------------------------------------

    fig.text(
        0.06, 0.035,
        f"{int(call['n_paths']):,} paths | "
        f"S0 = ${call['spot_price']:.0f} | "
        f"K = ${call['strike_price']:.0f} | "
        f"T = {call['maturity_years']:g}Y | "
        f"r = {call['risk_free_rate']:.0%} | "
        f"Volatility = {call['volatility']:.0%}",
        fontsize=9,
        color=MUTED,
    )

    # --------------------------------------------------
    # 8) Save figure
    # --------------------------------------------------

    save_figure(
        fig,
        "03_european_option_pricing.png",
    )


# ==================================================
# 8. Asian Option Pricing
# ==================================================

def plot_asian_option_pricing():

    """
    Compare European, arithmetic Asian, and geometric
    Asian options through reference price distributions,
    option valuation, and discounted payoff uncertainty.
    """

    # --------------------------------------------------
    # 1) Load research results
    # --------------------------------------------------

    comparison = pd.read_csv(
        RESULTS_DIR / "asian_averaging_comparison.csv"
    )

    comparison_index = comparison.set_index(
        ["product_type", "option_type"]
    )

    products = [
        ("european", "European", BLUE),
        ("arithmetic", "Arithmetic Asian", GOLD),
        ("geometric", "Geometric Asian", TEAL),
    ]

    # --------------------------------------------------
    # 2) Reproduce shared simulation paths
    # --------------------------------------------------

    _, paths = simulate_gbm_paths(
        S0=S0,
        T=T,
        drift=RISK_FREE_RATE - DIVIDEND_YIELD,
        sigma=VOLATILITY,
        n_paths=N_PATHS,
        n_steps=N_STEPS,
        seed=RANDOM_SEED,
    )

    reference_prices = {
        "european": paths[:, -1].copy(),
        "arithmetic": calculate_average_prices(
            paths,
            averaging_method="arithmetic",
        ),
        "geometric": calculate_average_prices(
            paths,
            averaging_method="geometric",
        ),
    }

    del paths

    # Reconcile regenerated distribution statistics
    # with the exported research results.

    for method, _, _ in products:

        np.testing.assert_allclose(
            np.mean(reference_prices[method]),
            comparison_index.loc[
                (method, "call"),
                "mean_reference_price",
            ],
            rtol=0,
            atol=1e-10,
        )

        np.testing.assert_allclose(
            np.std(
                reference_prices[method],
                ddof=1,
            ),
            comparison_index.loc[
                (method, "call"),
                "reference_price_std",
            ],
            rtol=0,
            atol=1e-10,
        )

    # --------------------------------------------------
    # 3) Figure layout
    # --------------------------------------------------

    fig = plt.figure(
        figsize=(9, 10),
        facecolor=BG,
    )

    gs = fig.add_gridspec(
        nrows=3,
        ncols=1,
        height_ratios=[1.20, 1.0, 1.0],
        left=0.13,
        right=0.94,
        top=0.865,
        bottom=0.105,
        hspace=0.70,
    )

    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    fig.text(
        0.06,
        0.965,
        "Asian Option Pricing",
        fontsize=24,
        fontweight="bold",
        color=TEXT,
        ha="left",
        va="top",
    )

    # Align all panel titles with the main title.

    for ax, panel_title in [
        (
            ax_a,
            "A. Reference Price Distributions",
        ),
        (
            ax_b,
            "B. Option Price Comparison",
        ),
        (
            ax_c,
            "C. Discounted Payoff Uncertainty",
        ),
    ]:

        position = ax.get_position()

        fig.text(
            0.06,
            position.y1 + 0.025,
            panel_title,
            fontsize=13,
            fontweight="bold",
            color=TEXT,
            ha="left",
            va="bottom",
        )

    # --------------------------------------------------
    # 4) Panel A: Empirical reference price densities
    # --------------------------------------------------

    all_prices = np.concatenate(
        list(reference_prices.values())
    )

    lower = np.percentile(all_prices, 0.1)
    upper = np.percentile(all_prices, 99.9)

    price_grid = np.linspace(
        lower,
        upper,
        500,
    )

    for method, label, color in products:

        values = reference_prices[method]

        density = gaussian_kde(
            values,
            bw_method="scott",
        )

        density_values = density(price_grid)

        ax_a.plot(
            price_grid,
            density_values,
            color=color,
            linewidth=2.0,
            label=label,
        )

        ax_a.fill_between(
            price_grid,
            density_values,
            color=color,
            alpha=0.07,
        )

    ax_a.axvline(
        K,
        color=MUTED,
        linestyle=":",
        linewidth=1.2,
        alpha=0.8,
    )

    ax_a.set_xlim(lower, upper)
    ax_a.set_ylim(bottom=0)

    ax_a.set_xlabel(
        "Reference price ($)",
        labelpad=8,
    )

    ax_a.set_ylabel(
        "Probability density",
        labelpad=8,
    )

    style_axis(ax_a)

    # --------------------------------------------------
    # 5) Shared grouped-bar plotting helper
    # --------------------------------------------------

    def plot_grouped_bars(
        ax,
        metric,
        ylabel,
        include_ci=False,
    ):

        x = np.arange(2)

        bar_width = 0.22

        max_value = 0.0

        for i, (method, label, color) in enumerate(
            products
        ):

            values = np.array([
                comparison_index.loc[
                    (method, option_type),
                    metric,
                ]
                for option_type in ("call", "put")
            ])

            positions = (
                x + (i - 1) * bar_width
            )

            error_bars = None

            if include_ci:

                error_bars = np.array([
                    comparison_index.loc[
                        (method, option_type),
                        "ci_half_width",
                    ]
                    for option_type in ("call", "put")
                ])

            bars = ax.bar(
                positions,
                values,
                width=bar_width * 0.88,
                color=color,
                alpha=0.95,
                edgecolor="none",
                yerr=error_bars,
                error_kw={
                    "ecolor": TEXT,
                    "elinewidth": 0.9,
                    "capsize": 2.5,
                    "capthick": 0.9,
                },
                zorder=3,
            )

            label_heights = (
                values + error_bars
                if include_ci
                else values
            )

            max_value = max(
                max_value,
                np.max(label_heights),
            )

            for bar, value, label_height in zip(
                bars,
                values,
                label_heights,
            ):

                ax.annotate(
                    f"${value:.2f}",
                    xy=(
                        bar.get_x()
                        + bar.get_width() / 2,
                        label_height,
                    ),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=TEXT,
                )

        ax.set_xticks(x)

        ax.set_xticklabels([
            "Call",
            "Put",
        ])

        ax.set_xlim(-0.55, 1.55)

        ax.set_ylim(
            0,
            max_value * 1.23,
        )

        ax.set_ylabel(
            ylabel,
            labelpad=8,
        )

        style_axis(ax)

        ax.grid(
            False,
            axis="x",
        )

        ax.set_axisbelow(True)

    # --------------------------------------------------
    # 6) Panel B: Option valuation
    # --------------------------------------------------

    plot_grouped_bars(
        ax=ax_b,
        metric="option_price",
        ylabel="Option price ($)",
        include_ci=True,
    )

    # --------------------------------------------------
    # 7) Panel C: Discounted payoff uncertainty
    # --------------------------------------------------

    plot_grouped_bars(
        ax=ax_c,
        metric="discounted_payoff_std",
        ylabel="Standard deviation ($)",
        include_ci=False,
    )

    # --------------------------------------------------
    # 8) Independent panel legends
    # --------------------------------------------------

    # Panel A: Line legend

    line_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=2.5,
            label=label,
        )
        for _, label, color in products
    ]

    ax_a.legend(
        handles=line_handles,
        loc="upper right",
        fontsize=8,
        frameon=False,
        handlelength=2.0,
        labelcolor=MUTED,
        borderaxespad=1.0,
        labelspacing=0.6,
    )

    # Panels B and C: Bar legends

    bar_handles = [
        Patch(
            facecolor=color,
            edgecolor="none",
            alpha=0.95,
            label=label,
        )
        for _, label, color in products
    ]

    for ax in (ax_b, ax_c):

        ax.legend(
            handles=bar_handles,
            loc="upper right",
            ncol=3,
            fontsize=8,
            frameon=False,
            handlelength=1.0,
            handletextpad=0.5,
            columnspacing=1.2,
            labelcolor=MUTED,
            borderaxespad=0.8,
        )

        # Reserve space above the bars for the legend.

        ymin, ymax = ax.get_ylim()

        ax.set_ylim(
            ymin,
            ymax * 1.12,
        )

    # --------------------------------------------------
    # 9) Minimal research footer
    # --------------------------------------------------

    fig.text(
        0.06,
        0.050,
        (
            f"{N_PATHS:,} paths | "
            f"S0 = ${S0:.0f} | "
            f"K = ${K:.0f} | "
            f"T = {T:g}Y | "
            f"r = {RISK_FREE_RATE:.0%} | "
            f"Volatility = {VOLATILITY:.0%}"
        ),
        fontsize=9,
        color=MUTED,
        ha="left",
    )

    fig.text(
        0.06,
        0.028,
        "Pricing error bars: 95% Monte Carlo confidence intervals.",
        fontsize=8,
        color=MUTED,
        ha="left",
    )

    save_figure(
        fig,
        "05_asian_option_pricing.png",
    )

# ============================================================
# 9. Option Pricing Accuracy Across Market Conditions
# ============================================================

def plot_pricing_consistency():
    """
    Visualize standardized Monte Carlo pricing errors
    across moneyness, volatility and maturity scenarios.

    Analytical benchmarks:
    - European options: Black-Scholes
    - Geometric Asian options: analytical pricing formula

    Statistical REVIEW observations are highlighted
    without changing the original simulation results.
    """

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import norm

    from config import RESULTS_DIR

    # --------------------------------------------------------
    # 1) Load research results
    # --------------------------------------------------------

    results = pd.read_csv(
        RESULTS_DIR / "pricing_consistency_results.csv"
    )

    data = results[
        results["product_type"].isin(
            ["european", "geometric"]
        )
        & results["analytical_price"].notna()
    ].copy()

    assert len(data) == 64, (
        "Unexpected number of analytical comparisons."
    )

    assert np.isfinite(data["z_score"]).all(), (
        "Non-finite standardized pricing errors."
    )

    confidence_level = float(
        data["confidence_level"].iloc[0]
    )

    z_critical = norm.ppf(
        (1.0 + confidence_level) / 2.0
    )

    # --------------------------------------------------------
    # 2) Product styles
    # --------------------------------------------------------

    product_styles = [
        {
            "product_type": "european",
            "option_type": "call",
            "label": "European Call",
            "color": BLUE,
            "marker": "o",
            "offset": -0.24,
        },
        {
            "product_type": "european",
            "option_type": "put",
            "label": "European Put",
            "color": BLUE,
            "marker": "D",
            "offset": -0.08,
        },
        {
            "product_type": "geometric",
            "option_type": "call",
            "label": "Geometric Asian Call",
            "color": GOLD,
            "marker": "o",
            "offset": 0.08,
        },
        {
            "product_type": "geometric",
            "option_type": "put",
            "label": "Geometric Asian Put",
            "color": GOLD,
            "marker": "D",
            "offset": 0.24,
        },
    ]

    panel_definitions = [
        (
            "moneyness",
            "A. Moneyness Sensitivity",
            "Spot Price ($)",
        ),
        (
            "volatility",
            "B. Volatility Sensitivity",
            "Annualized Volatility",
        ),
        (
            "maturity",
            "C. Maturity Sensitivity",
            "Time to Maturity",
        ),
    ]

    # --------------------------------------------------------
    # 3) Figure layout
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(9, 10),
        sharey=True,
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.95,
        top=0.87,
        bottom=0.14,
        hspace=0.65,
    )

    fig.text(
        0.06,
        0.965,
        "Option Pricing Accuracy Across Market Conditions",
        fontsize=17,
        fontweight="bold",
        color=TEXT,
        ha="left",
        va="top",
    )

    max_abs_z = float(
        data["z_score"].abs().max()
    )

    y_limit = max(
        3.0,
        np.ceil((max_abs_z + 0.35) * 2) / 2,
    )

    # --------------------------------------------------------
    # 4) Draw scenario panels
    # --------------------------------------------------------

    for ax, panel in zip(
        axes,
        panel_definitions,
    ):

        dimension, panel_title, x_label = panel

        subset = data[
            data["scenario_dimension"] == dimension
        ].copy()

        scenario_values = np.sort(
            subset["scenario_value"].unique()
        )

        x_positions = np.arange(
            len(scenario_values)
        )

        position_lookup = {
            value: index
            for index, value in enumerate(
                scenario_values
            )
        }

        # Nominal confidence region

        ax.axhspan(
            -z_critical,
            z_critical,
            color=BLUE,
            alpha=0.10,
            zorder=0,
        )

        ax.axhline(
            0.0,
            color=MUTED,
            linewidth=1.0,
            alpha=0.65,
            zorder=1,
        )

        for threshold in (
            -z_critical,
            z_critical,
        ):

            ax.axhline(
                threshold,
                color=TERRACOTTA,
                linestyle="--",
                linewidth=1.2,
                alpha=0.9,
                zorder=2,
            )

        # Product-level pricing errors

        for style in product_styles:

            product_data = subset[
                (
                    subset["product_type"]
                    == style["product_type"]
                )
                & (
                    subset["option_type"]
                    == style["option_type"]
                )
            ].sort_values("scenario_value")

            x = np.array([
                position_lookup[value]
                for value in product_data[
                    "scenario_value"
                ]
            ]) + style["offset"]

            z = product_data[
                "z_score"
            ].to_numpy()

            ax.scatter(
                x,
                z,
                color=style["color"],
                marker=style["marker"],
                s=48,
                edgecolors=BG,
                linewidths=0.65,
                alpha=0.98,
                zorder=4,
            )

            # Highlight statistical REVIEW points

            review_mask = (
                product_data["validation_status"]
                .eq("REVIEW")
                .to_numpy()
            )

            if review_mask.any():

                ax.scatter(
                    x[review_mask],
                    z[review_mask],
                    marker="o",
                    s=115,
                    facecolors="none",
                    edgecolors=TERRACOTTA,
                    linewidths=1.3,
                    zorder=5,
                )

        # Scenario-specific tick labels

        if dimension == "moneyness":

            tick_labels = [
                f"{value:.0f}"
                for value in scenario_values
            ]

        elif dimension == "volatility":

            tick_labels = [
                f"{value:.0%}"
                for value in scenario_values
            ]

        else:

            tick_labels = [
                "1Y"
                if np.isclose(value, 1.0)
                else f"{round(value * 12)}M"
                for value in scenario_values
            ]

        ax.set_xticks(x_positions)
        ax.set_xticklabels(tick_labels)

        ax.set_xlim(
            -0.55,
            len(scenario_values) - 0.45,
        )

        ax.set_ylim(
            -y_limit,
            y_limit,
        )

        ax.set_yticks([
            -3,
            -z_critical,
            0,
            z_critical,
            3,
        ])

        ax.set_yticklabels([
            "-3",
            f"-{z_critical:.2f}",
            "0",
            f"+{z_critical:.2f}",
            "+3",
        ])

        ax.set_xlabel(
            x_label,
            fontsize=10,
            labelpad=8,
        )

        ax.set_ylabel(
            "Z-score",
            fontsize=10,
            labelpad=8,
        )

        style_axis(ax)

        ax.grid(
            axis="x",
            visible=False,
        )

        # Left-aligned panel titles

        position = ax.get_position()

        fig.text(
            0.06,
            position.y1 + 0.025,
            panel_title,
            fontsize=12,
            fontweight="bold",
            color=TEXT,
            ha="left",
        )

    # --------------------------------------------------------
    # 5) Shared legend
    # --------------------------------------------------------

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker=style["marker"],
            linestyle="none",
            markerfacecolor=style["color"],
            markeredgecolor=BG,
            markersize=7,
            label=style["label"],
        )
        for style in product_styles
    ]

    legend_handles.extend([
        Patch(
            facecolor=BLUE,
            alpha=0.15,
            edgecolor="none",
            label="95% confidence region",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="none",
            markeredgecolor=TERRACOTTA,
            markeredgewidth=1.3,
            markersize=9,
            label="Statistical review",
        ),
    ])

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=3,
        fontsize=8.5,
        frameon=False,
        labelcolor=MUTED,
        handletextpad=0.6,
        columnspacing=1.8,
        labelspacing=0.8,
    )

    # --------------------------------------------------------
    # 6) Export
    # --------------------------------------------------------

    save_figure(
        fig,
        "06_pricing_consistency.png",
    )


# ============================================================
# 10. Monte Carlo Convergence Analysis
# ============================================================

def plot_monte_carlo_convergence():
    """
    Figure 08: Monte Carlo convergence analysis.

    Panel A:
        European call pricing estimates and confidence intervals.

    Panel B:
        Normalized mean standard error convergence.

    Panel C:
        Normalized empirical RMSE across random seeds.
    """

    # --------------------------------------------------------
    # 1) Load research results
    # --------------------------------------------------------

    results = pd.read_csv(
        RESULTS_DIR / "convergence_results.csv"
    )

    summary = pd.read_csv(
        RESULTS_DIR / "convergence_summary.csv"
    )

    rates = pd.read_csv(
        RESULTS_DIR / "convergence_rate_estimates.csv"
    )

    assert len(results) == 150
    assert len(summary) == 30
    assert len(rates) == 15

    sample_sizes = np.sort(
        summary["n_paths"].unique()
    )

    path_labels = [
        f"{int(n / 1000)}K"
        for n in sample_sizes
    ]

    products = [
        (
            "european_call",
            "European Call",
            BLUE,
            "o",
        ),
        (
            "european_put",
            "European Put",
            GOLD,
            "s",
        ),
        (
            "geometric_call",
            "Geometric Asian Call",
            TEAL,
            "^",
        ),
        (
            "geometric_put",
            "Geometric Asian Put",
            TERRACOTTA,
            "D",
        ),
    ]

    # --------------------------------------------------------
    # 2) Figure layout
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(9, 10),
    )

    ax_a, ax_b, ax_c = axes

    fig.subplots_adjust(
        left=0.13,
        right=0.95,
        top=0.89,
        bottom=0.09,
        hspace=0.72,
    )

    fig.text(
        0.06,
        0.965,
        "Monte Carlo Convergence Analysis",
        fontsize=17,
        fontweight="bold",
        color=TEXT,
    )

    for ax in axes:

        style_axis(ax)

        ax.set_xscale("log")

        ax.set_xticks(sample_sizes)
        ax.set_xticklabels(path_labels)

        ax.set_xlim(
            sample_sizes[0] * 0.8,
            sample_sizes[-1] * 1.25,
        )

        ax.minorticks_off()

        ax.set_xlabel(
            "Number of Simulation Paths",
            labelpad=8,
        )

    # --------------------------------------------------------
    # 3) Panel A: European call pricing convergence
    # --------------------------------------------------------

    selected_seed = 42

    call_results = (
        results.loc[
            (results["contract_id"] == "european_call")
            & (results["random_seed"] == selected_seed)
        ]
        .sort_values("n_paths")
    )

    assert len(call_results) == len(sample_sizes)

    analytical_price = float(
        call_results["analytical_price"].iloc[0]
    )

    x = call_results["n_paths"].to_numpy()

    prices = call_results["option_price"].to_numpy()

    lower_errors = (
        prices
        - call_results["ci_lower"].to_numpy()
    )

    upper_errors = (
        call_results["ci_upper"].to_numpy()
        - prices
    )

    ax_a.axhline(
        analytical_price,
        color=GOLD,
        linestyle="--",
        linewidth=1.8,
        label=f"Black-Scholes: ${analytical_price:.4f}",
        zorder=2,
    )

    ax_a.errorbar(
        x,
        prices,
        yerr=np.vstack([
            lower_errors,
            upper_errors,
        ]),
        fmt="o-",
        color=BLUE,
        ecolor=BLUE,
        linewidth=1.6,
        elinewidth=1.4,
        markersize=5,
        capsize=4,
        capthick=1.3,
        label="MC Estimate & 95% CI",
        zorder=3,
    )

    ax_a.set_ylabel("Option Price ($)")

    ax_a.legend(
        loc="upper right",
        fontsize=8,
        frameon=False,
        labelcolor=MUTED,
        handlelength=2,
    )

    ax_a.margins(y=0.22)

    # --------------------------------------------------------
    # 4) Panel B: Standard error convergence
    # --------------------------------------------------------

    theoretical_error = (
        sample_sizes / sample_sizes[0]
    ) ** (-0.5)

    ax_b.plot(
        sample_sizes,
        theoretical_error,
        color=TEXT,
        linestyle="--",
        linewidth=2.0,
        alpha=0.85,
        label="Theoretical Rate: -0.5",
        zorder=5,
    )

    for contract_id, label, color, marker in products:

        group = (
            summary.loc[
                summary["contract_id"] == contract_id
            ]
            .sort_values("n_paths")
        )

        assert len(group) == len(sample_sizes)

        slope = rates.loc[
            (rates["contract_id"] == contract_id)
            & (
                rates["metric"]
                == "mean_standard_error"
            ),
            "estimated_slope",
        ].iloc[0]

        ax_b.plot(
            group["n_paths"],
            group["normalized_mean_se"],
            color=color,
            marker=marker,
            markersize=4.5,
            linewidth=1.7,
            label=f"{label} ({slope:.3f})",
            alpha=0.9,
        )

    ax_b.set_yscale("log")

    ax_b.set_ylabel(
        "Normalized Standard Error"
    )

    ax_b.set_ylim(0.075, 1.7)

    ax_b.set_yticks([
        0.1,
        0.2,
        0.5,
        1.0,
    ])

    ax_b.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: f"{value:g}"
        )
    )

    ax_b.minorticks_off()

    ax_b.legend(
        loc="upper right",
        fontsize=7.5,
        frameon=False,
        labelcolor=MUTED,
        handlelength=2,
        labelspacing=0.6,
    )

    # --------------------------------------------------------
    # 5) Panel C: Empirical RMSE convergence
    # --------------------------------------------------------

    ax_c.plot(
        sample_sizes,
        theoretical_error,
        color=TEXT,
        linestyle="--",
        linewidth=1.8,
        alpha=0.85,
        label="Theoretical Rate: -0.5",
        zorder=2,
    )

    for contract_id, label, color, marker in products:

        group = (
            summary.loc[
                summary["contract_id"] == contract_id
            ]
            .sort_values("n_paths")
        )

        slope = rates.loc[
            (rates["contract_id"] == contract_id)
            & (
                rates["metric"]
                == "empirical_rmse"
            ),
            "estimated_slope",
        ].iloc[0]

        ax_c.plot(
            group["n_paths"],
            group["normalized_rmse"],
            color=color,
            marker=marker,
            markersize=5,
            linewidth=1.8,
            label=f"{label} ({slope:.3f})",
            zorder=3,
        )

    ax_c.set_yscale("log")

    ax_c.set_ylabel("Normalized Empirical RMSE")

    ax_c.set_yticks([
        0.05,
        0.1,
        0.2,
        0.5,
        1.0,
    ])

    ax_c.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: f"{value:g}"
        )
    )

    ax_c.minorticks_off()

    ax_c.set_ylim(
        0.035,
        max(ax_c.get_ylim()[1], 2.5),
    )

    ax_c.legend(
        loc="upper right",
        fontsize=7.5,
        frameon=False,
        labelcolor=MUTED,
        handlelength=2,
        labelspacing=0.6,
    )

    # --------------------------------------------------------
    # 6) Panel titles
    # --------------------------------------------------------

    panel_titles = [
        "A. European Call Pricing Convergence (Seed 42)",
        "B. Normalized Standard Error Convergence",
        "C. Normalized Empirical RMSE",
    ]

    for ax, title in zip(axes, panel_titles):

        position = ax.get_position()

        fig.text(
            0.06,
            position.y1 + 0.025,
            title,
            fontsize=12,
            fontweight="bold",
            color=TEXT,
        )

    # --------------------------------------------------------
    # 7) Save figure
    # --------------------------------------------------------

    save_figure(
        fig,
        "08_monte_carlo_convergence.png",
    )


# ============================================================
# 11. Rare-Event Sampling Analysis
# ============================================================

def plot_rare_event_sampling():
    """
    Figure 09: Rare-event sampling analysis.

    Panel A:
        Deep OTM pricing estimates across random seeds.

    Panel B:
        Observed and theoretical positive payoff counts.

    Panel C:
        Relative empirical RMSE and relative mean SE.
    """

    # --------------------------------------------------------
    # 1) Load research results
    # --------------------------------------------------------

    results = pd.read_csv(
        RESULTS_DIR / "convergence_results.csv"
    )

    summary = pd.read_csv(
        RESULTS_DIR / "convergence_summary.csv"
    )

    rare_results = (
        results.loc[
            results["contract_id"]
            == "deep_otm_geometric_call"
        ]
        .sort_values([
            "random_seed",
            "n_paths",
        ])
    )

    rare_summary = (
        summary.loc[
            summary["contract_id"]
            == "deep_otm_geometric_call"
        ]
        .sort_values("n_paths")
    )

    assert len(rare_results) == 30
    assert len(rare_summary) == 6

    sample_sizes = rare_summary[
        "n_paths"
    ].to_numpy()

    path_labels = [
        f"{int(n / 1000)}K"
        for n in sample_sizes
    ]

    analytical_price = float(
        rare_summary["analytical_price"].iloc[0]
    )

    seeds = sorted(
        rare_results["random_seed"].unique()
    )

    seed_colors = [
        BLUE,
        GOLD,
        TEAL,
        TERRACOTTA,
        MUTED,
    ]

    seed_markers = [
        "o",
        "s",
        "^",
        "D",
        "v",
    ]

    # --------------------------------------------------------
    # 2) Figure layout
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(9, 10),
    )

    ax_a, ax_b, ax_c = axes

    fig.subplots_adjust(
        left=0.13,
        right=0.95,
        top=0.89,
        bottom=0.09,
        hspace=0.72,
    )

    fig.text(
        0.06,
        0.965,
        "Rare-Event Sampling Analysis",
        fontsize=17,
        fontweight="bold",
        color=TEXT,
    )

    for ax in axes:

        style_axis(ax)

        ax.set_xlabel(
            "Number of Simulation Paths",
            labelpad=8,
        )

    # --------------------------------------------------------
    # 3) Panel A: Pricing estimates across seeds
    # --------------------------------------------------------

    ax_a.set_xscale("log")

    for seed, color, marker in zip(
        seeds,
        seed_colors,
        seed_markers,
    ):

        group = (
            rare_results.loc[
                rare_results["random_seed"] == seed
            ]
            .sort_values("n_paths")
        )

        ax_a.plot(
            group["n_paths"],
            group["option_price"],
            color=color,
            marker=marker,
            markersize=4.5,
            linewidth=1.5,
            alpha=0.9,
            label=f"Seed {seed}",
            zorder=3,
        )

    ax_a.axhline(
        analytical_price,
        color=TEXT,
        linestyle="--",
        linewidth=1.8,
        label=f"Analytical: ${analytical_price:.6f}",
        zorder=4,
    )

    zero_samples = rare_results.loc[
        rare_results["all_zero_payoffs"]
    ]

    if not zero_samples.empty:

        ax_a.scatter(
            zero_samples["n_paths"],
            zero_samples["option_price"],
            s=100,
            facecolors="none",
            edgecolors=TERRACOTTA,
            linewidths=1.8,
            zorder=6,
        )

        first_zero = zero_samples.iloc[0]

        ax_a.annotate(
            "All-zero sample",
            xy=(
                first_zero["n_paths"],
                first_zero["option_price"],
            ),
            xytext=(18, 42),
            textcoords="offset points",
            fontsize=8,
            color=TEXT,
            bbox={
                "facecolor": PANEL,
                "edgecolor": "none",
                "alpha": 0.95,
                "pad": 3,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": TERRACOTTA,
                "linewidth": 1.0,
            },
            zorder=7,
        )

    ax_a.set_ylabel("Option Price ($)")

    ax_a.yaxis.set_major_formatter(
        FuncFormatter(
            lambda value, _: f"{value:.3f}"
        )
    )

    ax_a.set_xticks(sample_sizes)
    ax_a.set_xticklabels(path_labels)

    ax_a.set_xlim(
        sample_sizes[0] * 0.8,
        sample_sizes[-1] * 1.25,
    )

    ax_a.minorticks_off()

    max_price = max(
        rare_results["option_price"].max(),
        analytical_price,
    )

    ax_a.set_ylim(
        -max_price * 0.06,
        max_price * 1.40,
    )

    ax_a.legend(
        loc="upper right",
        ncol=2,
        fontsize=7.5,
        frameon=False,
        labelcolor=MUTED,
        handlelength=1.8,
        columnspacing=1.2,
        labelspacing=0.6,
    )

    # --------------------------------------------------------
    # 4) Panel B: Positive payoff counts
    # --------------------------------------------------------

    x_positions = np.arange(
        len(sample_sizes)
    )

    observed_counts = rare_summary[
        "mean_positive_payoff_count"
    ].to_numpy()

    expected_counts = rare_summary[
        "expected_positive_payoff_count"
    ].to_numpy()

    min_counts = rare_summary[
        "min_positive_payoff_count"
    ].to_numpy()

    max_counts = rare_summary[
        "max_positive_payoff_count"
    ].to_numpy()

    bars = ax_b.bar(
        x_positions,
        observed_counts,
        width=0.48,
        color=BLUE,
        alpha=0.9,
        label="Observed Mean Count",
        zorder=3,
    )

    ax_b.errorbar(
        x_positions,
        observed_counts,
        yerr=np.vstack([
            observed_counts - min_counts,
            max_counts - observed_counts,
        ]),
        fmt="none",
        ecolor=MUTED,
        elinewidth=1.1,
        capsize=3,
        label="Across-Seed Min-Max Range",
        zorder=4,
    )

    ax_b.plot(
        x_positions,
        expected_counts,
        color=GOLD,
        linestyle="--",
        linewidth=1.8,
        marker="o",
        markersize=4.5,
        label="Theoretical Expected Count",
        zorder=5,
    )

    ax_b.set_xticks(x_positions)
    ax_b.set_xticklabels(path_labels)

    ax_b.set_ylabel("Positive Payoff Count")

    upper_limit = max(
        max_counts.max(),
        expected_counts.max(),
    )

    ax_b.set_ylim(
        0,
        upper_limit * 1.24,
    )

    for bar, observed, maximum, expected in zip(
        bars,
        observed_counts,
        max_counts,
        expected_counts,
    ):

        label_height = (
            max(maximum, expected)
            + upper_limit * 0.025
        )

        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            label_height,
            f"{observed:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT,
        )

    ax_b.legend(
        loc="upper left",
        fontsize=8,
        frameon=False,
        labelcolor=MUTED,
        handlelength=2,
        labelspacing=0.6,
    )

    # --------------------------------------------------------
    # 5) Panel C: Relative estimation precision
    # --------------------------------------------------------

    ax_c.set_xscale("log")

    relative_rmse = rare_summary[
        "relative_rmse_pct"
    ].to_numpy()

    relative_mean_se = rare_summary[
        "relative_mean_se_pct"
    ].to_numpy()

    ax_c.plot(
        sample_sizes,
        relative_rmse,
        color=BLUE,
        marker="o",
        markersize=5,
        linewidth=2,
        label="Relative Empirical RMSE",
        zorder=3,
    )

    ax_c.plot(
        sample_sizes,
        relative_mean_se,
        color=GOLD,
        marker="s",
        markersize=5,
        linewidth=2,
        label="Relative Mean Standard Error",
        zorder=3,
    )

    ax_c.set_xticks(sample_sizes)
    ax_c.set_xticklabels(path_labels)

    ax_c.set_xlim(
        sample_sizes[0] * 0.8,
        sample_sizes[-1] * 1.8,
    )

    ax_c.set_ylim(
        0,
        max(
            relative_rmse.max(),
            relative_mean_se.max(),
        ) * 1.25,
    )

    ax_c.set_ylabel("Relative Error / SE")

    ax_c.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax_c.minorticks_off()

    ax_c.annotate(
        f"{relative_rmse[-1]:.2f}%",
        xy=(
            sample_sizes[-1],
            relative_rmse[-1],
        ),
        xytext=(8, -5),
        textcoords="offset points",
        fontsize=9,
        fontweight="normal",
        color=BLUE,
    )

    ax_c.annotate(
        f"{relative_mean_se[-1]:.2f}%",
        xy=(
            sample_sizes[-1],
            relative_mean_se[-1],
        ),
        xytext=(8, 10),
        textcoords="offset points",
        fontsize=9,
        fontweight="normal",
        color=GOLD,
    )

    ax_c.legend(
        loc="upper right",
        fontsize=8,
        frameon=False,
        labelcolor=MUTED,
        handlelength=2,
        labelspacing=0.6,
    )

    # --------------------------------------------------------
    # 6) Panel titles
    # --------------------------------------------------------

    panel_titles = [
        "A. Deep OTM Pricing Across Random Seeds",
        "B. Observed vs. Expected Positive Payoff Counts",
        "C. Relative Estimation Precision",
    ]

    for ax, title in zip(axes, panel_titles):

        position = ax.get_position()

        fig.text(
            0.06,
            position.y1 + 0.025,
            title,
            fontsize=12,
            fontweight="bold",
            color=TEXT,
        )

    # --------------------------------------------------------
    # 7) Save figure
    # --------------------------------------------------------

    save_figure(
        fig,
        "09_rare_event_sampling.png",
    )

# --------------------------------------------------
# 12. Main execution
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("OPTION PRICING RESEARCH VISUALIZATIONS")
    print("=" * 60)

    # GBM simulation figures
    print("\nPreparing GBM visualization data...")

    gbm_data = prepare_gbm_visualization_data()

    plot_gbm_price_paths(gbm_data)
    plot_terminal_price_distribution(gbm_data)
    plot_european_option_pricing()
    plot_asian_option_pricing()

    # Model validation
    plot_pricing_consistency()
    plot_monte_carlo_convergence()
    plot_rare_event_sampling()

    # Release shared visualization data
    del gbm_data

    # Black-Scholes analytical figures
    plot_option_price_surface()
    plot_option_greeks_profiles()

    print("\nVisualization completed.")
    print("Charts saved to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
