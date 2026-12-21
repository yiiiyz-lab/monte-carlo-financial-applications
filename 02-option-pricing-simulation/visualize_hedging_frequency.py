"""Task 4.2: hedge-risk and turnover visualizations.
Reads Task 4.2 CSVs; does not regenerate Monte Carlo paths.
Run: python visualize_hedging_frequency.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from visualize_hedging import (
    BG, PANEL, TEXT, MUTED, GRID, BLUE, GOLD, TEAL, TERRACOTTA,
    STYLE, style_axis, panel_title, save_figure, RESULTS_DIR, FIGURES_DIR,
)

ORDER = ("unhedged", "static", "monthly", "biweekly", "weekly", "daily")
DYNAMIC = ORDER[2:]
LABELS = dict(zip(ORDER, ("Unhedged", "Static hedge", "Monthly", "Biweekly", "Weekly", "Daily")))
COLORS = dict(zip(ORDER, (TERRACOTTA, "#9A8E85", "#C08473", GOLD, BLUE, TEAL)))


def load_frequency_data(results_dir=RESULTS_DIR):
    """Read and reconcile full-sample physical-measure statistics."""
    results_dir = Path(results_dir)
    raw = pd.read_csv(results_dir / "hedging_frequency_results.csv")
    summary = pd.read_csv(results_dir / "hedging_frequency_summary.csv")
    validation = pd.read_csv(results_dir / "hedging_frequency_validation.csv")
    if validation["validation_status"].eq("FAIL").any():
        raise ValueError("Frequency exports contain failed numerical checks.")
    raw = raw.loc[raw["measure"].eq("P")].copy()
    summary = summary.loc[summary["measure"].eq("P")].set_index("strategy")
    if set(summary.index) != set(ORDER) or not summary.index.is_unique:
        raise ValueError("Expected exactly six P-measure strategy summaries.")
    summary = summary.loc[list(ORDER)]
    if (not summary["n_paths"].eq(len(raw)).all()
            or not raw["path_id"].is_unique
            or not np.allclose(summary["transaction_cost_rate"], 0)):
        raise ValueError("Inconsistent path counts, path IDs or cost assumption.")
    for strategy in ORDER:
        pnl = raw[f"pnl_{strategy}"].to_numpy()
        if not np.isfinite(pnl).all():
            raise ValueError(f"Invalid P&L observations: {strategy}")
        row = summary.loc[strategy]
        q = np.quantile(pnl, 1 - float(row["confidence_level"]))
        observed = [np.std(pnl, ddof=1), -q,
                    -np.mean(pnl[pnl <= q]), np.sqrt(np.mean(pnl**2))]
        expected = row[["pnl_std", "loss_var", "loss_es", "rmse_to_zero"]].to_numpy(float)
        np.testing.assert_allclose(observed, expected, rtol=1e-9, atol=1e-9)
        if strategy != "unhedged":
            turnover = raw[f"turnover_{strategy}"].to_numpy()
            if not np.isfinite(turnover).all() or np.any(turnover < 0):
                raise ValueError(f"Invalid turnover observations: {strategy}")
            np.testing.assert_allclose(np.mean(turnover), row["mean_rebalancing_turnover"],
                                       rtol=1e-9, atol=1e-9)
    if not np.allclose(summary["confidence_level"], summary["confidence_level"].iloc[0]):
        raise ValueError("Confidence levels differ across strategies.")
    return raw, summary


def plot_hedging_risk(raw, summary, figures_dir=FIGURES_DIR):
    """Figure 13: terminal P&L densities and full-sample risk comparison."""
    confidence = f"{summary['confidence_level'].iloc[0]:.0%}"
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(
            1, 2, figsize=(12.8, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
        fig.subplots_adjust(left=.085, right=.965, top=.82, bottom=.23, wspace=.38)
        fig.text(.075, .95, "Rebalancing Frequency & Hedging Risk",
                 ha="left", va="top", fontsize=23, weight="bold", color=TEXT)

        # KDEs use all observations and are not renormalized to the view.
        # A common window includes at least the central 99% of each sample.
        limit = np.ceil(max(
            np.max(np.abs(np.quantile(raw[f"pnl_{s}"], [.005, .995])))
            for s in DYNAMIC))
        x = np.linspace(-limit, limit, 500)
        style_axis(a)
        panel_title(a, "A. Terminal P&L distributions")
        density_max = 0.0
        for strategy in DYNAMIC:
            pnl = raw[f"pnl_{strategy}"].to_numpy()
            density = gaussian_kde(pnl)(x)
            density_max = max(density_max, density.max())
            a.fill_between(x, density, color=COLORS[strategy], alpha=.075, zorder=2)
            a.plot(x, density, color=COLORS[strategy], linewidth=2.0,
                   label=LABELS[strategy], zorder=3)
        a.axvline(0, color=MUTED, linestyle=(0, (4, 4)), linewidth=1.0, alpha=.8)
        a.set_xlim(-limit, limit)
        a.set_ylim(0, density_max * 1.10)
        a.set_xlabel("Terminal P&L (USD per option)", labelpad=9)
        a.set_ylabel("Probability density (per USD)", labelpad=9)
        a.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        a.yaxis.set_major_locator(MaxNLocator(nbins=5))
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=4,
                 frameon=False, fontsize=9.5, labelcolor=TEXT,
                 handlelength=1.65, columnspacing=1.1, handletextpad=.5)

        # Log-scale risk dots show all six strategies on a common scale.
        style_axis(b, grid_axis="x")
        panel_title(b, "B. Full-sample risk comparison")
        y = np.arange(len(ORDER))
        metrics = (
            ("pnl_std", "P&L Std", BLUE, "o", -.19),
            ("loss_var", f"{confidence} VaR", GOLD, "s", 0),
            ("loss_es", f"{confidence} ES", TERRACOTTA, "D", .19),
        )
        for name, label, color, marker, offset in metrics:
            values = summary[name].to_numpy(float)
            if np.any(values <= 0):
                raise ValueError("Figure 13 log scale requires positive risk metrics.")
            b.scatter(values, y + offset, s=44, marker=marker, color=color,
                      edgecolors=PANEL, linewidth=.5, zorder=4, label=label)
        b.set_xscale("log")
        low = float(summary[["pnl_std", "loss_var", "loss_es"]].min().min())
        high = float(summary[["pnl_std", "loss_var", "loss_es"]].max().max())
        b.set_xlim(low*.72, high*1.35)
        b.xaxis.set_major_locator(FixedLocator([.5, 1, 2, 5, 10, 20, 50]))
        b.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        b.xaxis.set_minor_locator(NullLocator())
        b.set_yticks(y, [LABELS[s] for s in ORDER])
        b.set_ylim(len(ORDER)-.5, -.5)
        b.set_xlabel("Terminal risk (USD per option, log scale)", labelpad=9)
        for boundary in np.arange(.5, len(ORDER)-.5, 1):
            b.axhline(boundary, color=GRID, alpha=.45, linewidth=.6, zorder=1)
        b.legend(loc="upper center", bbox_to_anchor=(.5, -.19),
                 ncol=3, frameon=False, fontsize=9.5,
                 labelcolor=TEXT, columnspacing=1.0, handletextpad=.3)

        fig.text(.075, .038,
                 "Physical measure (P) | Zero costs | KDE view contains at least 99% of each dynamic sample; risk metrics use all paths.",
                 fontsize=8.3, color=MUTED, ha="left")
        save_figure(fig, figures_dir, "13_rebalancing_frequency_risk.png")


def plot_hedging_turnover(summary, figures_dir=FIGURES_DIR):
    """Figure 14: empirical risk/turnover relationship, no cost optimization."""
    hedged = summary.loc[list(ORDER[1:])]
    turnover = hedged["mean_rebalancing_turnover"].to_numpy(float)
    rmse = hedged["rmse_to_zero"].to_numpy(float)
    if not np.isfinite(turnover).all() or not np.isfinite(rmse).all():
        raise ValueError("Nonfinite turnover or RMSE.")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10.8, 6.75))
        fig.subplots_adjust(left=.105, right=.935, top=.86, bottom=.15)
        fig.text(.075, .95, "Hedging Precision vs. Trading Turnover",
                 ha="left", va="top", fontsize=23, weight="bold", color=TEXT)
        style_axis(ax, grid_axis="both")
        # Connect observed points only: not a fitted or optimized frontier.
        ax.plot(turnover, rmse, color=MUTED, alpha=.65, linewidth=1.65,
                linestyle=(0, (4, 3)), zorder=2)
        xmax = max(turnover) * 1.18
        ymax = max(rmse) * 1.17
        ax.set_xlim(-xmax*.035, xmax)
        ax.set_ylim(0, ymax)
        offsets = {
            "static": (13, 11), "monthly": (12, 18), "biweekly": (0, -12),
            "weekly": (12, 18), "daily": (-12, 17),
        }
        for i, strategy in enumerate(ORDER[1:]):
            color = COLORS[strategy]
            ax.scatter(turnover[i], rmse[i], s=100, color=color,
                       edgecolor=BG, linewidth=1.3, zorder=5)
            offset = offsets[strategy]
            ha = {"static": "left", "monthly": "left",
                  "biweekly": "center", "weekly": "left", "daily": "right"}[strategy]
            count = int(hedged.loc[strategy, "n_rebalances"])
            ax.annotate(
                f"{LABELS[strategy]}\n${rmse[i]:.2f}  |  {count} rebalances",
                xy=(turnover[i], rmse[i]), xytext=offset, textcoords="offset points",
                fontsize=10, color=color, ha=ha, va="bottom" if offset[1]>0 else "top",
                linespacing=1.45,
                arrowprops={"arrowstyle": "-", "color": color, "lw": .7, "alpha": .65},
                annotation_clip=False, zorder=6,
            )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.set_xlabel("Mean cumulative rebalancing turnover (USD per option)", labelpad=12)
        ax.set_ylabel("Terminal hedging RMSE (USD per option)", labelpad=12)
        fig.text(.075, .04,
                 "Physical measure (P) | Zero transaction costs | "
                 "Turnover and rebalance counts exclude initial hedge establishment and expiry.",
                 color=MUTED, fontsize=8.5, ha="left")
        save_figure(fig, figures_dir, "14_hedging_precision_turnover.png")


def main():
    raw, summary = load_frequency_data()
    plot_hedging_risk(raw, summary)
    plot_hedging_turnover(summary)
    print("Rebalancing frequency visualizations completed.")


if __name__ == "__main__":
    main()
