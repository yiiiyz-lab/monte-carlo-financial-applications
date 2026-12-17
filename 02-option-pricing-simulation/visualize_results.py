
"""
Project 02: Option Pricing & Hedging Risk Simulation

Research visualizations for analytical option pricing,
Monte Carlo valuation, model validation, and hedging risk.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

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
)

from black_scholes import (
    black_scholes_price,
    black_scholes_delta,
    black_scholes_gamma,
    black_scholes_vega,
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
# 5. Main execution
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("OPTION PRICING RESEARCH VISUALIZATIONS")
    print("=" * 60)

    plot_option_price_surface()
    plot_option_greeks_profiles()

    print("\nVisualization completed.")
    print("Charts saved to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
