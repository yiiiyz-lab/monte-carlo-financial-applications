"""Phase 4 — hedging risk research visualizations.

Task 4.1 reads the dynamic delta-hedging CSVs and writes Figure 12.
Run: python visualize_hedging.py
No Monte Carlo paths are regenerated.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
from matplotlib.lines import Line2D

from config import K

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"

BG = "#101A2B"
PANEL = "#152236"
TEXT = "#E5EAF2"
MUTED = "#A9B6C9"
GRID = "#344358"
BLUE = "#648FB5"
GOLD = "#C2A36B"
TEAL = "#91B5A8"
TERRACOTTA = "#B96954"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.weight": "normal",
    "font.size": 10,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.axisbelow": True,
    "savefig.facecolor": BG,
    "text.parse_math": False,
}

PATH_STYLES = (
    ("terminal_spot_p05", "Terminal spot P05", TERRACOTTA),
    ("terminal_spot_p50", "Terminal spot P50", BLUE),
    ("terminal_spot_p95", "Terminal spot P95", GOLD),
)


def style_axis(ax, grid_axis="y"):
    ax.set_facecolor(PANEL)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=10, pad=5)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.65, alpha=0.55)


def panel_title(ax, title):
    ax.set_title(title, loc="left", pad=11, fontsize=13,
                 weight="bold", color=TEXT)


def save_figure(fig, figures_dir, filename):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / filename, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Figure saved: {filename}")


def pnl_histogram(ax, pnl, stats, color, title):
    """Full-support histogram; probability per bin, not a density overlay."""
    pnl = np.asarray(pnl, dtype=float)
    if len(pnl) == 0 or not np.isfinite(pnl).all():
        raise ValueError("P&L observations must be finite and nonempty.")
    bins = np.linspace(float(pnl.min()), float(pnl.max()), 71)
    if not np.all(np.diff(bins) > 0):
        raise ValueError("P&L sample is degenerate.")
    counts, _, _ = ax.hist(
        pnl, bins=bins, weights=np.full(len(pnl), 1.0 / len(pnl)),
        color=color, edgecolor=PANEL, linewidth=0.35, alpha=0.95, zorder=3,
    )
    style_axis(ax)
    panel_title(ax, title)
    ax.set_ylabel("Paths per bin (%)", labelpad=8)
    ax.set_xlabel("Terminal P&L (USD per option)", fontsize=10, labelpad=9)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ymax = counts.max()
    ax.set_ylim(0, ymax * 1.25)
    span = float(pnl.max() - pnl.min())
    ax.set_xlim(pnl.min() - 0.025 * span, pnl.max() + 0.065 * span)

    # Zero and the lower 5% terminal outcome are different references.
    ax.axvline(0, color=MUTED, linestyle=(0, (3, 3)), linewidth=1.1, zorder=4)
    ax.axvline(stats["p05"], color=GOLD, linestyle=(0, (4, 3)),
               linewidth=1.45, zorder=4)
    # Numeric risk statistics above the histogram have the same placement
    # and formatting for both strategies; avoid duplicating axis labels.
    ax.text(
        0.03, 0.95,
        f"Std: USD {stats['pnl_std']:.2f}  |  95% VaR: USD {stats['loss_var']:.2f}",
        transform=ax.transAxes, va="top", ha="left",
        fontsize=9.5, color=TEXT, weight="normal",
        bbox={"facecolor": PANEL, "edgecolor": "none", "pad": 3.0, "alpha": 0.92},
        zorder=6,
    )


def plot_dynamic_delta_hedging(results_dir=RESULTS_DIR, figures_dir=FIGURES_DIR):
    """Figure 12 — price paths, hedge delta, and terminal risk distributions."""
    results_dir = Path(results_dir)
    raw = pd.read_csv(results_dir / "delta_hedging_results.csv")
    history = pd.read_csv(results_dir / "delta_hedging_paths.csv")
    summary = pd.read_csv(results_dir / "delta_hedging_summary.csv")

    # P is the primary realized-risk measure; Q is retained in the CSVs
    # for numerical and statistical model validation.
    raw = raw.loc[raw["measure"].eq("P")].copy()
    history = history.loc[history["measure"].eq("P")].copy()
    summary = summary.loc[summary["measure"].eq("P")].set_index("strategy")
    if len(raw) != int(summary.loc["delta_hedged", "n_paths"]):
        raise ValueError("P-measure path count does not match the summary.")
    if set(history["representative_path"]) != {name for name, _, _ in PATH_STYLES}:
        raise ValueError("Missing representative paths.")

    unhedged = summary.loc["unhedged"]
    hedged = summary.loc["delta_hedged"]
    n_paths = len(raw)
    n_steps = int(hedged["n_steps"])
    confidence = float(hedged["confidence_level"])
    if not np.isclose(confidence, 0.95):
        raise ValueError("Figure 12 currently labels the baseline 95% loss VaR.")

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.1))
        fig.subplots_adjust(left=0.097, right=0.965, top=0.86,
                            bottom=0.145, hspace=0.55, wspace=0.29)
        fig.text(0.078, 0.963, "Dynamic Delta Hedging Performance",
                 ha="left", va="top", fontsize=24, weight="bold", color=TEXT)
        a, b, c, d = axes.flatten()
        for ax in (a, b):
            style_axis(ax)
            ax.set_xlim(0, n_steps)
            ax.set_xticks([0, 63, 126, 189, 252])
            ax.set_xlabel("Trading day", fontsize=10, labelpad=9)

        # Path selection is based on terminal spot, not on realized hedge P&L.
        for key, label, color in PATH_STYLES:
            path = history.loc[history["representative_path"].eq(key)].sort_values("step")
            if len(path) != n_steps + 1:
                raise ValueError(f"Incomplete time-series data: {key}")
            a.plot(path["step"], path["spot_price"], color=color,
                   linewidth=1.65, alpha=0.93, zorder=3)
            b.plot(path["step"], path["stock_position"], color=color,
                   linewidth=1.65, alpha=0.93, zorder=3)
        a.axhline(K, color=MUTED, alpha=0.75, linestyle=(0, (4, 3)),
                  linewidth=1.0, zorder=2)
        a.set_ylabel("Underlying price (USD)", labelpad=9)
        b.set_ylabel("Shares held per short call", labelpad=9)
        b.set_ylim(-0.04, 1.04)
        b.set_yticks([0, .25, .5, .75, 1.0])
        b.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))
        panel_title(a, "A. Representative underlying paths")
        panel_title(b, "B. Dynamic hedge positions")

        path_handles = [
            Line2D([0], [0], color=color, linewidth=2.2, label=label)
            for _, label, color in PATH_STYLES
        ] + [Line2D([0], [0], color=MUTED, linestyle="--", linewidth=1.2, label="Strike")]
        fig.legend(
            handles=path_handles, loc="lower center", bbox_to_anchor=(0.53, 0.478),
            ncol=4, frameon=False, fontsize=10.0, labelcolor=TEXT,
            columnspacing=1.9, handlelength=2.0,
        )

        pnl_histogram(c, raw["unhedged_pnl"], unhedged,
                      TERRACOTTA, "C. Unhedged terminal P&L")
        pnl_histogram(d, raw["hedged_pnl"], hedged,
                      TEAL, "D. Delta-hedged terminal P&L")

        # A single shared legend applies to both P&L distributions.
        fig.legend(
            handles=[
                Line2D([0], [0], color=MUTED, linestyle="--", label="Zero P&L"),
                Line2D([0], [0], color=GOLD, linestyle="--", label="5th P&L percentile"),
            ],
            loc="lower center", bbox_to_anchor=(0.53, 0.043),
            ncol=2, frameon=False, fontsize=9.5, labelcolor=TEXT,
        )
        fig.text(
            0.078, 0.018,
            "P&L histograms cover the full sample range using separate horizontal scales. "
            "Probability per bin depends on bin width.",
            ha="left", va="bottom", fontsize=8.5, color=MUTED,
        )
        save_figure(fig, figures_dir, "12_dynamic_delta_hedging.png")


def main():
    print("=" * 60)
    print("HEDGING RISK RESEARCH VISUALIZATIONS")
    print("=" * 60)
    plot_dynamic_delta_hedging()
    print("\nVisualization completed.")
    print("Charts saved to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
