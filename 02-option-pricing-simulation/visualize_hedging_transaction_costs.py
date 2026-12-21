
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from visualize_hedging import (
    BG, PANEL, TEXT, MUTED, GRID, BLUE, GOLD, TEAL, TERRACOTTA,
    STYLE, style_axis, panel_title, save_figure, RESULTS_DIR, FIGURES_DIR,
)
from visualize_hedging_frequency import ORDER, LABELS, COLORS

HEDGED = ORDER[1:]
DYNAMIC = ORDER[2:]
COST_BPS = (0, 1, 5, 10, 25, 50)
COST_COLORS = {0: BLUE, 10: TEAL, 25: GOLD, 50: TERRACOTTA}
COST_REFERENCE = 10


def reconstruct(raw, strategy, bps):
    """Return gross, terminal fee components (open/rebalance/close), net."""
    gross = raw[f"gross_pnl_{strategy}"].to_numpy(float)
    rate = bps / 10000
    if strategy == "unhedged":
        parts = np.zeros((3, len(gross)))
    else:
        parts = rate * np.vstack([
            raw["opening_fv_notional"].to_numpy(float),
            raw[f"rebalance_fv_notional_{strategy}"].to_numpy(float),
            raw[f"closing_notional_{strategy}"].to_numpy(float),
        ])
    return gross, parts, gross - parts.sum(axis=0)


def load_cost_data(results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)
    raw = pd.read_csv(results_dir / "hedging_cost_components.csv")
    summary = pd.read_csv(results_dir / "hedging_cost_summary.csv")
    tradeoff = pd.read_csv(results_dir / "hedging_cost_tradeoff.csv")
    validation = pd.read_csv(results_dir / "hedging_cost_validation.csv")
    if validation["validation_status"].eq("FAIL").any():
        raise ValueError("Cost exports contain failed checks.")
    raw = raw.loc[raw["measure"].eq("P")].copy()
    summary = summary.loc[summary["measure"].eq("P")].set_index(["strategy", "cost_bps"])
    tradeoff = tradeoff.loc[tradeoff["measure"].eq("P")].set_index("cost_bps")
    expected = {(s, b) for s in ORDER for b in COST_BPS}
    if (set(summary.index) != expected or not summary.index.is_unique
            or not raw["path_id"].is_unique or not summary["n_paths"].eq(len(raw)).all()
            or set(tradeoff.index) != set(COST_BPS) or not tradeoff.index.is_unique):
        raise ValueError("Inconsistent P-measure cost experiment grid.")
    if not np.allclose(summary["confidence_level"], summary["confidence_level"].iloc[0]):
        raise ValueError("Confidence levels differ across strategies.")

    # Reconstruct every P-measure scenario and reconcile the exported metrics.
    for s, b in sorted(expected):
        gross, parts, net = reconstruct(raw, s, b)
        if not np.isfinite(net).all() or (parts < 0).any():
            raise ValueError(f"Invalid P&L or cost component: {s}, {b}")
        row = summary.loc[(s, b)]
        q = np.quantile(net, 1-row["confidence_level"])
        observed = [gross.mean(), parts.sum(axis=0).mean(), net.mean(),
                    np.std(net, ddof=1), np.sqrt(np.mean(net**2)),
                    -q, -np.mean(net[net <= q])]
        columns = ["mean_gross_pnl", "mean_terminal_cost", "mean_pnl", "pnl_std",
                   "rmse_to_zero", "loss_var", "loss_es"]
        np.testing.assert_allclose(observed, row[columns].to_numpy(float),
                                   rtol=1e-9, atol=1e-9)
    for b in COST_BPS:
        observed = summary.xs(b, level="cost_bps").loc[list(HEDGED)]
        for metric, name in (("rmse_to_zero", "min_rmse"), ("loss_es", "min_es")):
            values = observed[metric]
            winner = tradeoff.loc[b, f"{name}_strategy"]
            value = tradeoff.loc[b, "min_net_rmse" if name == "min_rmse" else "min_net_es"]
            np.testing.assert_allclose(value, values.min(), rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(values.loc[winner], values.min(), rtol=1e-9, atol=1e-9)
    print("P-measure reconstruction and tradeoff reconciliation: PASS")
    return raw, summary, tradeoff


def plot_cost_impact(raw, summary, figures_dir=FIGURES_DIR):
    """Figure 15: P&L density shifts and terminal cost decomposition."""
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 6.5),
                                    gridspec_kw={"width_ratios": [1.04, 1.0]})
        fig.subplots_adjust(left=.083, right=.965, top=.82, bottom=.23, wspace=.37)
        fig.text(.075, .951, "Transaction Cost Impact on Hedging P&L",
                 fontsize=23, weight="bold", color=TEXT, va="top")

        selected = (0, 10, 25, 50)
        distributions = {cost: reconstruct(raw, "daily", cost)[2] for cost in selected}
        lo = np.floor(min(np.quantile(x, .005) for x in distributions.values()))
        hi = np.ceil(max(np.quantile(x, .995) for x in distributions.values()))
        x = np.linspace(lo, hi, 500)
        style_axis(a)
        panel_title(a, "A. Daily hedge: net P&L distributions")
        ymax = 0.0
        for cost in selected:
            z = gaussian_kde(distributions[cost])(x)
            ymax = max(ymax, z.max())
            color = COST_COLORS[cost]
            a.plot(x, z, color=color, linewidth=2.1, label=f"{cost} bps", zorder=3)
            a.fill_between(x, 0, z, color=color, alpha=.07, zorder=2)
        a.axvline(0, color=MUTED, linestyle=(0,(4,4)), linewidth=1, zorder=4)
        a.set_xlim(lo, hi)
        a.set_ylim(0, 1.1*ymax)
        a.set_xlabel("Terminal P&L (USD per option)", labelpad=9)
        a.set_ylabel("Probability density (per USD)", labelpad=9)
        a.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        a.yaxis.set_major_locator(MaxNLocator(nbins=5))
        a.legend(loc="upper center", bbox_to_anchor=(.5,-.18), ncol=4,
                 frameon=False, fontsize=9.5, labelcolor=TEXT,
                 handlelength=1.6, handletextpad=.45, columnspacing=1.15)

        style_axis(b, grid_axis="x")
        panel_title(b, f"B. Terminal cost breakdown ({COST_REFERENCE} bps)")
        y = np.arange(len(HEDGED))
        components = np.array([reconstruct(raw, s, COST_REFERENCE)[1].mean(axis=1)
                               for s in HEDGED])
        totals = components.sum(axis=1)
        left = np.zeros(len(HEDGED))
        cost_palette = (BLUE, GOLD, TEAL)
        cost_labels = ("Opening", "Rebalancing", "Closing")
        for j, (label, color) in enumerate(zip(cost_labels, cost_palette)):
            b.barh(y, components[:,j], left=left, height=.48, color=color,
                   alpha=.96, edgecolor=PANEL, linewidth=.5, label=label, zorder=3)
            left += components[:,j]
        for yy, amount in zip(y, totals):
            b.text(amount+.014*totals.max(), yy, f"USD {amount:.2f}", va="center",
                   ha="left", fontsize=10, color=TEXT, weight="bold", zorder=4)
        b.set_yticks(y, [LABELS[s] for s in HEDGED])
        b.invert_yaxis()
        b.set_xlim(0, totals.max()*1.27)
        b.xaxis.set_major_locator(MaxNLocator(nbins=5))
        b.set_xlabel("Mean terminal cost (USD per option)", labelpad=9)
        b.legend(loc="upper center", bbox_to_anchor=(.5,-.18), ncol=3,
                 frameon=False, fontsize=9.5, labelcolor=TEXT, columnspacing=1.15)
        fig.text(.075,.035,
                 "Physical measure (P) | Density window contains at least 99% of each sample | Cost components are valued at expiry.",
                 color=MUTED, fontsize=8.6)
        save_figure(fig, figures_dir, "15_transaction_cost_impact.png")


def contrast_color(rgba):
    """Choose dark or light text by relative luminance for heatmap cells."""
    rgb = np.asarray(rgba[:3])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb+.055)/1.055)**2.4)
    luminance = np.dot(linear, [.2126, .7152, .0722])
    return "#172033" if luminance > .21 else "#F4F5F5"


def plot_cost_heatmap(summary, tradeoff, figures_dir=FIGURES_DIR):
    """Figure 16: RMSE across tested hedges and discrete cost levels."""
    matrix = summary["rmse_to_zero"].unstack("cost_bps").loc[list(HEDGED), list(COST_BPS)]
    values = matrix.to_numpy(float)
    cmap = LinearSegmentedColormap.from_list(
        "cost_risk", ["#EEE5D3", "#C9A77C", "#B77965", "#884A47", "#482F3B"])
    normalizer = LogNorm(vmin=float(values.min()), vmax=float(values.max()))
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9.7, 6.1))
        fig.subplots_adjust(left=.18, right=.84, top=.84, bottom=.23)
        fig.text(.5,.95,"Hedging Frequency–Cost Trade-off",
                 fontsize=23, weight="bold", color=TEXT, va="top", ha="center")
        heat = ax.imshow(values, cmap=cmap, norm=normalizer, aspect="auto",
                         interpolation="nearest")
        ax.set_xticks(np.arange(len(COST_BPS)), [str(b) for b in COST_BPS])
        ax.set_yticks(np.arange(len(HEDGED)), [LABELS[s] for s in HEDGED])
        ax.set_xlabel("Transaction cost per stock trade (bps)", labelpad=12)
        ax.tick_params(length=0, pad=9, labelsize=11, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(len(HEDGED)+1):
            ax.axhline(i-.5, color=BG, linewidth=2.0)
        for j in range(len(COST_BPS)+1):
            ax.axvline(j-.5, color=BG, linewidth=2.0)
        for i, s in enumerate(HEDGED):
            for j, cost in enumerate(COST_BPS):
                val = values[i,j]
                winner = s == tradeoff.loc[cost,"min_rmse_strategy"]
                color = contrast_color(cmap(normalizer(val)))
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=12, color=color, weight="bold" if winner else "normal")
                if winner:
                    ax.add_patch(Rectangle((j-.44,i-.44),.88,.88,fill=False,
                                           edgecolor=color,linewidth=1.7,zorder=5))
        cax = fig.add_axes([.866,.245,.022,.58])
        cbar = fig.colorbar(heat,cax=cax)
        cbar.set_label("Net RMSE (USD per option, log scale)",labelpad=10,color=MUTED,fontsize=10)
        cbar.ax.tick_params(colors=MUTED,length=0,labelsize=9,pad=5)
        cbar.outline.set_visible(False)
        ticks = [t for t in (.5,1,2,3,5,6) if values.min() <= t <= values.max()]
        cbar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        cbar.ax.minorticks_off()
        fig.legend(handles=[Rectangle((0,0),1,1,fill=False,edgecolor=TEXT,linewidth=1.6,
                                      label="Lowest net RMSE at each cost level (P measure)")],
                   loc="lower center",bbox_to_anchor=(.51,.045),frameon=False,
                   fontsize=10,labelcolor=TEXT,handlelength=1.25)
        save_figure(fig, figures_dir, "16_hedging_frequency_cost_heatmap.png")


def plot_cost_tradeoffs(summary, tradeoff, figures_dir=FIGURES_DIR):
    """Figure 17: compare RMSE and tail risk objectives across cost levels."""
    confidence = f"{summary['confidence_level'].iloc[0]:.0%}"
    with plt.rc_context(STYLE):
        fig,(a,b)=plt.subplots(1,2,figsize=(12.8,6.3))
        fig.subplots_adjust(left=.085,right=.962,top=.82,bottom=.205,wspace=.27)
        fig.text(.075,.95,"Hedging Strategy Comparison across Transaction Costs",
                 fontsize=21,weight="bold",color=TEXT,va="top")
        for ax, metric, title, winner_column in (
            (a,"rmse_to_zero","A. Net hedging error","min_rmse_strategy"),
            (b,"loss_es",f"B. {confidence} Expected Shortfall","min_es_strategy"),
        ):
            style_axis(ax)
            panel_title(ax,title)
            for s in DYNAMIC:
                row=summary.xs(s,level="strategy").loc[list(COST_BPS)]
                ax.plot(COST_BPS,row[metric],color=COLORS[s],marker="o",
                        markersize=3.8,linewidth=2.0, label=LABELS[s],zorder=3)
            for cost in COST_BPS:
                winner=tradeoff.loc[cost,winner_column]
                value=summary.loc[(winner,cost),metric]
                # If an omitted static hedge ever wins, fail rather than hide it.
                if winner not in DYNAMIC:
                    raise ValueError("A non-dynamic strategy won; expand Figure 17 series.")
                ax.scatter(cost,value,s=55 if cost in (0,1,50) else 90,
                           facecolors="none",edgecolors=TEXT,linewidths=1.25,zorder=5)
                if cost in (25,50):
                    ax.annotate(LABELS[winner],xy=(cost,value),
                                xytext=(9,-14) if cost==25 else (-7,-14),textcoords="offset points",
                                ha="left" if cost==25 else "right",va="top",color=COLORS[winner],fontsize=9,
                                weight="bold")
            ax.set_xlim(-1.5,51.5)
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(FixedLocator([0,5,10,25,50]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_xlabel("Transaction cost per stock trade (bps)",labelpad=10)
            ax.set_ylabel("Net RMSE (USD per option)" if metric=="rmse_to_zero"
                          else "Net ES (USD per option)",labelpad=10)
        legend = [Line2D([0],[0],color=COLORS[s],marker="o",linewidth=2,
                         label=LABELS[s]) for s in DYNAMIC]
        legend += [Line2D([0],[0],color=TEXT,marker="o",markerfacecolor="none",
                          markersize=9,linestyle="none",label="Lowest observed risk")]
        fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.52,.06),
                   frameon=False,ncol=5,fontsize=10,labelcolor=TEXT,columnspacing=1.7)
        fig.text(.075,.025,"Physical measure (P) | Outlined markers identify minima among tested hedges, at sampled cost levels only.",
                 color=MUTED,fontsize=8.5)
        save_figure(fig,figures_dir,"17_hedging_strategy_cost_comparison.png")


def main():
    raw, summary, tradeoff = load_cost_data()
    plot_cost_impact(raw,summary)
    plot_cost_heatmap(summary,tradeoff)
    plot_cost_tradeoffs(summary,tradeoff)
    print("Transaction cost visualizations completed.")


if __name__=="__main__":
    main()
