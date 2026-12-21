
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from visualize_hedging import (
    BG, TEXT, MUTED, BLUE, GOLD, GRID, STYLE, style_axis, panel_title,
    save_figure, RESULTS_DIR, FIGURES_DIR,
)

GRIDS = {
    "realized_volatility": [.10, .15, .20, .25, .30],
    "hedging_volatility": [.10, .15, .20, .25, .30],
    "strike": [80, 90, 100, 110, 120],
    "maturity": [21, 63, 126, 252],
}
COSTS = (0, 10)
COLORS = {0: BLUE, 10: GOLD}
MARKERS = {0: "o", 10: "s"}
METRICS = [
    "trade_premium", "mean_gross_pnl", "mean_terminal_cost", "mean_pnl",
    "pnl_std", "rmse_to_zero", "rmse_pct_of_premium", "loss_var", "loss_es",
]


def load_sensitivity_data(results_dir=RESULTS_DIR):
    """Check summary consistency and compare the prior daily-hedge baseline."""
    root = Path(results_dir)
    scenarios = pd.read_csv(root / "hedging_sensitivity_scenarios.csv")
    summary = pd.read_csv(root / "hedging_sensitivity_summary.csv")
    validation = pd.read_csv(root / "hedging_sensitivity_validation.csv")
    prior = pd.read_csv(root / "hedging_cost_summary.csv")
    if len(scenarios) != 19 or not scenarios["scenario_id"].is_unique:
        raise ValueError("Expected 19 uniquely named scenario records.")
    if validation.empty or not validation["validation_status"].isin(["PASS", "REVIEW"]).all():
        raise ValueError("Sensitivity exports contain failed or unknown checks.")
    if validation.loc[validation["category"].ne("STATISTICAL"),
                      "validation_status"].ne("PASS").any():
        raise ValueError("Non-statistical checks must all pass.")
    expected = {(m, s, b) for m in ("P", "Q") for s in scenarios["scenario_id"] for b in COSTS}
    actual = set(summary[["measure", "scenario_id", "cost_bps"]].itertuples(index=False, name=None))
    if actual != expected or len(summary) != len(expected):
        raise ValueError("Incomplete or duplicated sensitivity experiment grid.")
    if not np.isfinite(summary[METRICS].to_numpy(float)).all():
        raise ValueError("Nonfinite sensitivity statistics.")
    if (summary["trade_premium"].le(0).any() or summary["mean_terminal_cost"].lt(0).any()
            or summary["pnl_std"].lt(0).any() or summary["n_paths"].le(1).any()):
        raise ValueError("Invalid premium, transaction cost, or dispersion.")
    for name in ("n_paths", "random_seed", "confidence_level", "spot_price"):
        if summary[name].nunique() != 1:
            raise ValueError(f"Inconsistent assumption across scenarios: {name}")

    # Cross-file descriptions and scenario grids.
    for dim, values in GRIDS.items():
        exported = scenarios.loc[scenarios["scenario_dimension"].eq(dim), "scenario_value"]
        np.testing.assert_allclose(np.sort(exported), values)
    scenario_cols = ["scenario_dimension", "scenario_value", "realized_volatility",
                     "hedging_volatility", "pricing_volatility", "strike_price",
                     "n_steps", "maturity_years", "moneyness", "is_baseline"]
    joined = summary.merge(scenarios, on="scenario_id", suffixes=("_summary", "_scenario"),
                           validate="many_to_one")
    for col in scenario_cols:
        if col in ("scenario_dimension", "is_baseline"):
            if not joined[f"{col}_summary"].eq(joined[f"{col}_scenario"]).all():
                raise ValueError(f"Cross-file scenario inconsistency: {col}")
        else:
            np.testing.assert_allclose(joined[f"{col}_summary"], joined[f"{col}_scenario"])

    # These identities concern summary statistics, not a re-simulation.
    np.testing.assert_allclose(summary["mean_pnl"],
                               summary["mean_gross_pnl"] - summary["mean_terminal_cost"],
                               atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(summary["rmse_to_zero"]**2,
                               summary["mean_pnl"]**2 + summary["pnl_std"]**2
                               * (1 - 1/summary["n_paths"]), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(summary["rmse_pct_of_premium"],
                               100*summary["rmse_to_zero"]/summary["trade_premium"],
                               atol=1e-9, rtol=1e-9)
    if np.isclose(summary["confidence_level"].iloc[0], .95):
        np.testing.assert_allclose(summary["loss_var"], -summary["p05"], atol=1e-9, rtol=1e-9)
    if (summary["loss_es"] < summary["loss_var"] - 1e-9).any():
        raise ValueError("Loss ES should not be less than loss VaR.")
    vol = summary.loc[summary["scenario_dimension"].isin(
        ["realized_volatility", "hedging_volatility"])]
    np.testing.assert_allclose(vol["trade_premium"], vol["trade_premium"].iloc[0], atol=1e-9)
    base = summary.loc[summary["is_baseline"]]
    if len(base) != 16:
        raise ValueError("Expected four baseline aliases per measure and cost.")
    baseline_metrics = ["mean_gross_pnl", "mean_terminal_cost", "mean_pnl",
                        "pnl_std", "rmse_to_zero", "loss_var", "loss_es"]
    for (m, b), sample in base.groupby(["measure", "cost_bps"]):
        reference = prior.loc[prior["measure"].eq(m) & prior["cost_bps"].eq(b)
                              & prior["strategy"].eq("daily")]
        if len(reference) != 1:
            raise ValueError("Missing prior daily hedge baseline.")
        expected_metrics = np.repeat(reference[baseline_metrics].to_numpy(float),
                                     len(sample), axis=0)
        np.testing.assert_allclose(sample[baseline_metrics].to_numpy(float), expected_metrics,
                                   rtol=1e-9, atol=1e-9)
    print("Sensitivity grid, metric identities and Task 4.3 baseline reconciliation: PASS")
    return summary.loc[summary["measure"].eq("P")].copy()


def line_panel(ax, data, dimension, metric, title, ylabel, positive=False):
    """Paired cost scenarios; only observed grid points are connected."""
    style_axis(ax)
    panel_title(ax, title)
    values = np.array(GRIDS[dimension])
    volatility = dimension.endswith("volatility")
    if volatility:
        x, baseline = 100*values, 20
        xlabel = ("Realized volatility" if dimension == "realized_volatility"
                  else "Hedging volatility")
        ticklabels = [f"{v:.0f}%" for v in x]
    elif dimension == "strike":
        x, baseline = values, 100
        xlabel = "Strike price (USD)"
        ticklabels = [f"{v:g}" for v in x]
    else:
        x, baseline = values/21, 12
        xlabel = "Time to maturity (months)"
        ticklabels = [f"{v:g}" for v in x]

    ax.axvline(baseline, color=MUTED, linewidth=1.0, linestyle=(0, (4, 4)),
               alpha=.7, zorder=1)
    low, high = np.inf, -np.inf
    for cost in COSTS:
        g = data.loc[data["scenario_dimension"].eq(dimension) & data["cost_bps"].eq(cost)]
        g = g.sort_values("scenario_value")
        np.testing.assert_allclose(g["scenario_value"], values)
        y = g[metric].to_numpy(float)
        low, high = min(low, y.min()), max(high, y.max())
        ax.plot(x, y, color=COLORS[cost], marker=MARKERS[cost], markersize=5.4,
                linewidth=2.05, markeredgecolor=BG, markeredgewidth=.65,
                label=f"{cost} bps", zorder=4)
    span = max(high-low, .1)
    if positive:
        ax.set_ylim(0, high + .16*max(high, span))
    else:
        ax.axhline(0, color=MUTED, linewidth=.85, alpha=.70, zorder=2)
        ax.set_ylim(min(low, 0)-.12*span, max(high, 0)+.12*span)
    ax.set_xlim(x.min()-.05*(x.max()-x.min()), x.max()+.05*(x.max()-x.min()))
    ax.set_xticks(x, ticklabels)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if metric == "rmse_pct_of_premium":
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    # Subtle tick emphasis on the common reference point.
    for tick, xx in zip(ax.get_xticklabels(), x):
        if np.isclose(xx, baseline):
            tick.set_color(TEXT)
            tick.set_fontweight("bold")


def make_figure(title):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    fig.subplots_adjust(left=.098, right=.965, top=.855, bottom=.165,
                        wspace=.34, hspace=.54)
    fig.text(.075, .953, title, ha="left", va="top",
             fontsize=23, weight="bold", color=TEXT)
    return fig, axes.ravel()


def add_common_legend(fig):
    handles = [
        Line2D([0], [0], color=COLORS[b], marker=MARKERS[b],
               linewidth=2.0, markersize=5.5, markeredgecolor=BG, label=f"{b} bps")
        for b in COSTS
    ]
    handles.append(Line2D([0],[0], color=MUTED, linewidth=1.1,
                          linestyle=(0, (4,4)), label="Baseline parameter"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.066),
               frameon=False, ncol=3, fontsize=10, labelcolor=TEXT,
               handlelength=2.4, columnspacing=2.2)


def plot_volatility_mismatch(data, figures_dir=FIGURES_DIR):
    """Figure 18: separate pricing/realized mismatch from hedge-delta mismatch."""
    level = f"{data['confidence_level'].iloc[0]:.0%}"
    with plt.rc_context(STYLE):
        fig, (a,b,c,d) = make_figure("Volatility Mismatch & Hedging Risk")
        line_panel(a, data, "realized_volatility", "mean_pnl",
                   "A. Realized volatility: mean P&L", "Mean P&L (USD per option)")
        line_panel(b, data, "realized_volatility", "loss_es",
                   f"B. Realized volatility: {level} ES", "Loss ES (USD per option)")
        line_panel(c, data, "hedging_volatility", "rmse_to_zero",
                   "C. Hedging volatility: net RMSE", "RMSE (USD per option)", positive=True)
        line_panel(d, data, "hedging_volatility", "loss_es",
                   f"D. Hedging volatility: {level} ES", "Loss ES (USD per option)", positive=True)
        add_common_legend(fig)
        fig.text(.075, .031,
                 "Physical measure (P) | Fixed pricing volatility: 20% | Other volatility held at 20% | Negative ES: mean P&L in the worst tail is positive.",
                 color=MUTED, fontsize=8.4)
        save_figure(fig, figures_dir, "18_volatility_mismatch_hedging_risk.png")


def plot_contract_sensitivity(data, figures_dir=FIGURES_DIR):
    """Figure 19: absolute and premium-normalized hedging precision."""
    with plt.rc_context(STYLE):
        fig, (a,b,c,d) = make_figure("Moneyness & Maturity Sensitivity")
        line_panel(a, data, "strike", "rmse_to_zero",
                   "A. Moneyness: absolute hedging error", "Net RMSE (USD per option)", positive=True)
        line_panel(b, data, "maturity", "rmse_to_zero",
                   "B. Maturity: absolute hedging error", "Net RMSE (USD per option)", positive=True)
        line_panel(c, data, "strike", "rmse_pct_of_premium",
                   "C. Moneyness: relative hedging error", "Net RMSE / initial premium", positive=True)
        line_panel(d, data, "maturity", "rmse_pct_of_premium",
                   "D. Maturity: relative hedging error", "Net RMSE / initial premium", positive=True)
        # Share y-scales across panels within each row to facilitate comparison.
        for pair in ((a,b),(c,d)):
            ymax = max(ax.get_ylim()[1] for ax in pair)
            for ax in pair:
                ax.set_ylim(0, ymax)
        add_common_legend(fig)
        spot = data["spot_price"].iloc[0]
        fig.text(.075,.031,
                 f"Physical measure (P) | Initial spot: USD {spot:g} | Premium repriced for each contract | Relative error is RMSE divided by initial premium.",
                 color=MUTED, fontsize=8.4)
        save_figure(fig, figures_dir, "19_moneyness_maturity_sensitivity.png")


def main():
    data = load_sensitivity_data()
    plot_volatility_mismatch(data)
    plot_contract_sensitivity(data)
    print("Hedging sensitivity visualizations completed.")


if __name__ == "__main__":
    main()
