
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, FixedLocator, MaxNLocator
from matplotlib.patches import Patch

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"

# Match the existing Project 02 research palette.
BG = "#101A2B"
PANEL = "#152236"
TEXT = "#E5EAF2"
MUTED = "#A9B6C9"
GRID = "#344358"
BLUE = "#648FB5"
GOLD = "#C2A36B"
TEAL = "#91B5A8"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.weight": "normal",
    "font.size": 10,
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.axisbelow": True,
    "savefig.facecolor": BG,
    "text.parse_math": False,
}

CONTRACTS = [
    ("european_call", "European Call"),
    ("european_put", "European Put"),
    ("arithmetic_call", "Arithmetic Asian Call"),
    ("arithmetic_put", "Arithmetic Asian Put"),
    ("geometric_call", "Geometric Asian Call"),
    ("geometric_put", "Geometric Asian Put"),
]


def style_axis(ax, grid_axis="y"):
    """Restrained grid lines and consistent institutional styling."""
    ax.set_facecolor(PANEL)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=10, pad=6)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.65, alpha=0.55)


def header(fig, title, subtitle, x=0.075):
    fig.text(x, 0.963, title, fontsize=24, weight="bold",
             color=TEXT, ha="left", va="top")
    fig.text(x, 0.913, subtitle, fontsize=10.5, color=MUTED,
             ha="left", va="top")


def footer(fig, text, x=0.075):
    fig.text(x, 0.035, text, fontsize=8.5, color=MUTED,
             ha="left", va="bottom")


def panel_title(ax, label, title):
    ax.set_title(f"{label}. {title}", loc="left", pad=12,
                 fontsize=13, weight="bold", color=TEXT)


def save_figure(fig, figures_dir, filename):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / filename
    fig.savefig(path, dpi=220, facecolor=BG)
    plt.close(fig)
    print(f"Figure saved: {filename}")


def plot_variance_reduction_efficiency(results_dir=RESULTS_DIR,
                                       figures_dir=FIGURES_DIR):
    """Figure 10 — compare RMS SE reduction for six path-based contracts."""
    summary = pd.read_csv(Path(results_dir) / "variance_reduction_summary.csv")
    n_paths = int(summary["n_paths"].max())
    data = summary.loc[
        summary["experiment"].eq("path_based")
        & summary["n_paths"].eq(n_paths)
    ].copy()
    pivot = data.pivot(index="contract_id", columns="method",
                       values="se_reduction_pct").reindex([c for c, _ in CONTRACTS])
    if pivot["antithetic"].isna().any():
        raise ValueError("Missing antithetic results at the maximum budget.")

    number_seeds = int(data["n_seeds"].iloc[0])
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11.5, 7.1))
        fig.subplots_adjust(left=0.235, right=0.94, top=0.812, bottom=0.15)
        header(
            fig, "Variance Reduction Efficiency",
            f"{n_paths:,} total paths per experiment  |  {number_seeds} random seeds  |  "
            "RMS standard error relative to matched plain Monte Carlo",
        )
        y = np.arange(len(CONTRACTS))
        bar_height = 0.29
        for method, offset, color in (
            ("antithetic", -0.17, BLUE),
            ("control_variate", 0.17, GOLD),
        ):
            values = pivot[method].to_numpy()
            valid = np.isfinite(values)
            row_offsets = np.full(len(y), offset)
            if method == "antithetic":
                row_offsets[pivot["control_variate"].isna().to_numpy()] = 0.0
            rows = y[valid] + row_offsets[valid]
            ax.barh(rows, values[valid], height=bar_height,
                    color=color, edgecolor="none", zorder=3)
            for row, value in zip(rows, values[valid]):
                positive = value >= 0
                ax.text(value + (1.3 if positive else -1.3), row,
                        f"{value:.1f}%", va="center",
                        ha="left" if positive else "right",
                        fontsize=10, color=TEXT, weight="bold")

        # Keep all contract groups aligned; no artificial zero CV bars.
        ax.set_yticks(y, [label for _, label in CONTRACTS], fontsize=11)
        ax.invert_yaxis()
        ax.set_ylim(len(CONTRACTS) - 0.45, -0.60)
        for boundary in (1.5, 3.5):
            ax.axhline(boundary, color=GRID, linewidth=0.75, alpha=0.7)
        minimum = float(np.nanmin(pivot[["antithetic", "control_variate"]].to_numpy()))
        ax.set_xlim(0 if minimum >= 0 else minimum - 9, 111)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
        ax.set_xlabel("Standard error reduction", fontsize=11, labelpad=13)
        style_axis(ax, grid_axis="x")
        ax.tick_params(axis="y", labelsize=11)
        ax.legend(
            handles=[
                Patch(facecolor=BLUE, label="Antithetic Variates"),
                Patch(facecolor=GOLD, label="Control Variates"),
            ],
            loc="lower left", bbox_to_anchor=(0, 1.025),
            ncol=2, frameon=False, fontsize=10.5,
            labelcolor=TEXT, columnspacing=2.1, handlelength=1.3,
        )
        footer(
            fig,
            "Control variate budgets include the 10% pilot allocation. "
            "Control variates were not tested for geometric Asian contracts.",
        )
        save_figure(fig, figures_dir, "10_variance_reduction_efficiency.png")


def plot_importance_sampling_analysis(results_dir=RESULTS_DIR,
                                      figures_dir=FIGURES_DIR):
    """Figure 11 — four complementary rare-event pricing diagnostics."""
    results_dir = Path(results_dir)
    summary = pd.read_csv(results_dir / "importance_sampling_sensitivity.csv")
    raw = pd.read_csv(results_dir / "variance_reduction_results.csv")

    n_paths = int(summary["n_paths"].max())
    data = summary.loc[summary["n_paths"].eq(n_paths)].sort_values("shift")
    if data["shift"].duplicated().any() or len(data) < 2:
        raise ValueError("Expected one importance sampling row per tested shift.")

    shift = data["shift"].to_numpy()
    n_seeds = int(data["n_seeds"].iloc[0])
    benchmark = float(data["analytical_price"].iloc[0])
    vrr = data["variance_reduction_ratio"].to_numpy()
    best = int(np.nanargmax(vrr))
    rare = raw.loc[
        raw["experiment"].eq("rare_event_direct")
        & raw["n_paths"].eq(n_paths)
    ].copy()

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.9))
        fig.subplots_adjust(left=0.098, right=0.963, top=0.846,
                            bottom=0.115, hspace=0.45, wspace=0.30)
        header(
            fig, "Importance Sampling & Rare-Event Pricing",
            f"Deep OTM Geometric Asian Call  |  {n_paths:,} samples per shift  |  "
            f"{n_seeds} random seeds  |  Analytical price: USD {benchmark:.6f}",
            x=0.078,
        )
        a, b, c, d = axes.flatten()
        for ax in axes.flatten():
            style_axis(ax)
            ax.set_xlim(float(shift.min()) - 0.38, float(shift.max()) + 0.38)
            ax.set_xticks(shift)
            ax.set_xlabel("Importance sampling shift (θ)", fontsize=9.5, labelpad=8)

        # A. Estimated estimator-variance reduction relative to unshifted MC.
        panel_title(a, "A", "Variance reduction ratio")
        a.set_yscale("log")
        a.plot(shift, vrr, color=BLUE, linewidth=2.1,
               marker="o", markersize=5.2, zorder=3)
        a.scatter(shift[best], vrr[best], s=76, color=GOLD,
                  edgecolors=PANEL, linewidths=1.1, zorder=5)
        a.set_ylim(0.8, 1900)
        a.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        a.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}×"))
        a.set_ylabel("Variance ratio (log scale)", labelpad=9)
        for j, (x, y) in enumerate(zip(shift, vrr)):
            if not np.isfinite(y) or y <= 0:
                continue
            a.annotate(f"{y:,.0f}×", (x, y), xytext=(0, 8),
                       textcoords="offset points", ha="center",
                       fontsize=9, color=GOLD if j == best else TEXT,
                       weight="bold" if j == best else "normal")

        # B. The five independent-seed estimates, not an artificial CI.
        panel_title(b, "B", "Pricing accuracy across seeds")
        for j, x in enumerate(shift):
            values = rare.loc[rare["shift"].eq(x), "option_price"].to_numpy()
            if len(values) != n_seeds:
                raise ValueError(f"Incomplete seed results for shift {x}.")
            offsets = np.linspace(-0.12, 0.12, len(values))
            b.scatter(x + offsets, values, color=BLUE, alpha=0.70,
                      edgecolors=PANEL, linewidths=0.4, s=27, zorder=3,
                      label="Individual seed" if j == 0 else None)
        b.axhline(benchmark, color=GOLD, linestyle=(0, (4, 3)),
                  linewidth=1.35, zorder=2, label="Analytical price")
        b.scatter(shift, data["mean_option_price"], marker="D",
                  color=TEAL, linewidths=0.65, edgecolors=PANEL,
                  s=44, zorder=4, label="Mean estimate")
        b.set_ylabel("Option price (USD)", labelpad=9)
        b.yaxis.set_major_locator(MaxNLocator(nbins=5))
        b.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.4f}"))
        low = min(float(rare["option_price"].min()), benchmark)
        high = max(float(rare["option_price"].max()), benchmark)
        padding = max((high - low) * 0.15, 0.00002)
        b.set_ylim(low - padding, high + padding)
        b.legend(loc="upper right", fontsize=8.2, frameon=True,
                 facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                 scatterpoints=1, borderpad=0.6, labelspacing=0.45)

        # C. More exercise events under the proposal, same Q target.
        panel_title(c, "C", "Proposal vs. risk-neutral exercise")
        proposal = 100 * data["mean_proposal_exercise_probability"].to_numpy()
        weighted = 100 * data["mean_weighted_q_exercise_probability"].to_numpy()
        theoretical = 100 * float(data["mean_theoretical_q_exercise_probability"].iloc[0])
        c.set_yscale("log")
        c.plot(shift, proposal, color=GOLD, marker="o", markersize=5,
               linewidth=2.0, label="Proposal probability", zorder=3)
        c.axhline(theoretical, color=MUTED, linewidth=1.15,
                  linestyle=(0, (4, 3)), label="Theoretical Q", zorder=2)
        c.plot(shift, weighted, color=TEAL, marker="s", markersize=4.5,
               linewidth=1.35, label="Weighted Q estimate", zorder=4)
        c.set_ylim(0.075, 150)
        c.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
        c.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        c.set_ylabel("Exercise probability (log scale)", labelpad=9)
        c.annotate(f"{proposal[-1]:.1f}%", (shift[-1], proposal[-1]),
                   xytext=(-2, 7), textcoords="offset points",
                   ha="right", color=GOLD, fontsize=9)
        c.annotate(f"Theoretical Q: {theoretical:.4f}%",
                   (shift[-1], theoretical), xytext=(0, 8),
                   textcoords="offset points", ha="right", color=MUTED, fontsize=8.5)
        c.legend(loc="upper left", fontsize=8.2, frameon=True,
                 facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                 borderpad=0.6, labelspacing=0.45)

        # D. Concentration of weighted payoff contributions.
        panel_title(d, "D", "Weighted payoff effective sample size")
        ess = data["mean_weighted_payoff_ess"].to_numpy()
        colors = [GOLD if i == best else BLUE for i in range(len(shift))]
        d.bar(shift, ess, width=0.48, color=colors, edgecolor="none", zorder=3)
        d.set_ylim(0, float(np.max(ess)) * 1.20)
        d.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        d.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        d.set_ylabel("Weighted payoff ESS", labelpad=9)
        for i, (x, value) in enumerate(zip(shift, ess)):
            d.annotate(f"{value:,.0f}", (x, value), xytext=(0, 5),
                       textcoords="offset points", ha="center",
                       color=GOLD if i == best else TEXT, fontsize=9,
                       weight="bold" if i == best else "normal")

        footer(
            fig,
            "Each shift uses the same sampling budget. Weighted estimates target Q; "
            "payoff ESS measures contribution concentration, not independent path count.",
            x=0.078,
        )
        save_figure(fig, figures_dir, "11_importance_sampling_analysis.png")


def main():
    print("=" * 60)
    print("VARIANCE REDUCTION RESEARCH VISUALIZATIONS")
    print("=" * 60)
    plot_variance_reduction_efficiency()
    plot_importance_sampling_analysis()
    print("\nVisualization completed.")
    print("Charts saved to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
