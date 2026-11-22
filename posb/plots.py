"""Matplotlib figures for the research report.

All figures are written as 150 dpi PNGs under ``figures/``.  Only Matplotlib is
used (no seaborn and no interactive backend).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CONFIG

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

COLORS = plt.get_cmap("tab10").colors
BENCHMARK_COLORS = {"spy_buy_hold": "#111111", "sixty_forty": "#7f7f7f"}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def plot_efficient_frontier(
    frontier: pd.DataFrame,
    static: pd.DataFrame,
    returns: pd.DataFrame,
    rf: float,
    path: Path,
) -> Path:
    """Frontier, CML, static portfolios and individual ETFs in risk/return space."""
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.plot(frontier["vol"], frontier["target_return"], color="#1f77b4", lw=2, label="Efficient frontier")

    panel = returns[list(CONFIG.universe)]
    mu = panel.mean() * CONFIG.trading_days
    vol = panel.std() * np.sqrt(CONFIG.trading_days)
    ax.scatter(vol, mu, s=22, color="#999999", alpha=0.85, label="Individual ETF")
    for ticker in panel.columns:
        ax.annotate(ticker, (vol[ticker], mu[ticker]), fontsize=7, color="#666666",
                    xytext=(4, 3), textcoords="offset points")

    points = {
        "Min variance": ("min_variance", "o", COLORS[2]),
        "Max Sharpe": ("max_sharpe", "s", COLORS[3]),
        "Risk parity": ("risk_parity", "^", COLORS[4]),
        "Equal weight": ("equal_weight", "D", COLORS[1]),
    }
    for label, (name, marker, color) in points.items():
        ax.scatter(
            float(static.loc[name, "ann_vol"]),
            float(static.loc[name, "ann_return"]),
            marker=marker,
            s=85,
            color=color,
            edgecolor="white",
            zorder=5,
            label=label,
        )

    best = static["sharpe"].astype(float).idxmax()
    slope = float(static.loc[best, "sharpe"])
    x_max = float(max(frontier["vol"].max(), vol.max())) * 1.05
    ax.plot([0, x_max], [rf, rf + slope * x_max], "--", color="#d62728", lw=1.3,
            label="Capital market line")

    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised expected return")
    ax.set_title("Full-sample efficient frontier (2012-2024, Ledoit-Wolf covariance)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_equity_curves(equity: pd.DataFrame, path: Path) -> Path:
    """Log-scale cumulative net return for every strategy and benchmark."""
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    growth = (1.0 + equity).cumprod()
    color_index = 0
    for column in growth.columns:
        if column in BENCHMARK_COLORS:
            ax.plot(growth.index, growth[column], color=BENCHMARK_COLORS[column],
                    lw=2.1, label=column, zorder=4)
            continue
        color = COLORS[color_index % len(COLORS)]
        color_index += 1
        style = "-" if column.endswith("_M") else "--"
        ax.plot(growth.index, growth[column], style, color=color, lw=1.1,
                alpha=0.9, label=column)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_title("Walk-forward equity curves, net of transaction costs")
    ax.legend(ncol=2, fontsize=6.8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_drawdowns(equity: pd.DataFrame, metrics: pd.DataFrame, path: Path) -> Path:
    """Underwater chart for the top strategies plus both benchmarks."""
    strategy_names = [c for c in equity.columns if c not in BENCHMARK_COLORS]
    sharpe = metrics.loc[strategy_names, "sharpe"].astype(float).sort_values(ascending=False)
    selected = list(sharpe.index[:3]) + list(BENCHMARK_COLORS)
    growth = (1.0 + equity[selected]).cumprod()
    underwater = growth / growth.cummax() - 1.0

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for i, column in enumerate(selected):
        color = BENCHMARK_COLORS.get(column, COLORS[i % len(COLORS)])
        ax.plot(underwater.index, underwater[column] * 100.0, lw=1.3,
                color=color, label=column)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("Underwater curves: top strategies and benchmarks")
    ax.legend(ncol=2, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_weights(
    max_sharpe_weights: pd.DataFrame,
    risk_parity_weights: pd.DataFrame,
    path: Path,
) -> Path:
    """Stacked target weights for max-Sharpe and risk-parity (monthly)."""
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 7.2), sharex=True)
    for ax, weights, title in (
        (axes[0], max_sharpe_weights, "Max-Sharpe weights (monthly rebalance)"),
        (axes[1], risk_parity_weights, "Risk-parity weights (monthly rebalance)"),
    ):
        w = weights.reindex(columns=list(CONFIG.universe)).fillna(0.0)
        ax.stackplot(w.index, [w[c].to_numpy() for c in w.columns],
                     labels=w.columns, colors=COLORS[: len(w.columns)], alpha=0.92)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Weight")
        ax.set_title(title, loc="left", fontsize=10)
    axes[1].set_xlabel("Rebalance date")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, loc="lower center", fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_risk_decomposition(decomposition: pd.DataFrame, path: Path) -> Path:
    """Stacked bar of systematic vs idiosyncratic variance shares per strategy."""
    strategies = decomposition[decomposition["category"] == "strategy"].copy()
    strategies = strategies.loc[
        [n for n in strategies.index if n not in BENCHMARK_COLORS]
    ]
    systematic = strategies["systematic_share"].astype(float) * 100.0
    idio = strategies["idio_share"].astype(float) * 100.0

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    y = np.arange(len(strategies))
    ax.barh(y, systematic, color="#1f77b4", label="Systematic")
    ax.barh(y, idio, left=systematic, color="#ff7f0e", label="Idiosyncratic")
    ax.set_yticks(y)
    ax.set_yticklabels(strategies.index, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of total return variance (%)")
    ax.set_title("Systematic vs idiosyncratic variance by strategy")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_turnover_vs_cost(metrics: pd.DataFrame, path: Path) -> Path:
    """Annual turnover versus annual cost drag, coloured by rebalance frequency."""
    names = [n for n in metrics.index if n not in BENCHMARK_COLORS]
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for name in names:
        row = metrics.loc[name]
        marker = "o" if name.endswith("_M") else "s"
        color = COLORS[0] if name.endswith("_M") else COLORS[3]
        ax.scatter(
            float(row["avg_annual_turnover"]),
            float(row["annual_cost_drag_bps"]),
            marker=marker,
            s=60,
            color=color,
            edgecolor="white",
            zorder=4,
        )
        ax.annotate(name.replace("_M", "").replace("_Q", ""),
                    (float(row["avg_annual_turnover"]), float(row["annual_cost_drag_bps"])),
                    fontsize=7, xytext=(5, 3), textcoords="offset points")
    ax.scatter([], [], marker="o", color=COLORS[0], label="Monthly")
    ax.scatter([], [], marker="s", color=COLORS[3], label="Quarterly")
    ax.set_xlabel("Average annual turnover (one-way)")
    ax.set_ylabel("Annual cost drag (bps)")
    ax.set_title("Turnover versus realised transaction-cost drag")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_all_plots(
    returns: pd.DataFrame,
    rf: float,
    results_dir: Path = RESULTS,
    figures_dir: Path = FIGURES,
) -> list[Path]:
    """Load generated tables and write all six report figures."""
    _style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    frontier = pd.read_csv(results_dir / "frontier.csv")
    static = pd.read_csv(results_dir / "static_portfolios.csv", index_col=0)
    equity = pd.read_csv(results_dir / "equity_curves.csv", index_col=0, parse_dates=True)
    metrics = pd.read_csv(results_dir / "backtest_metrics.csv", index_col=0)
    decomposition = pd.read_csv(results_dir / "risk_decomposition.csv", index_col=0)
    max_sharpe_weights = pd.read_csv(
        results_dir / "weights_max_sharpe_M.csv", index_col=0, parse_dates=True
    )
    risk_parity_weights = pd.read_csv(
        results_dir / "weights_risk_parity_M.csv", index_col=0, parse_dates=True
    )

    paths = [
        plot_efficient_frontier(frontier, static, returns, rf, figures_dir / "efficient_frontier.png"),
        plot_equity_curves(equity, figures_dir / "equity_curves.png"),
        plot_drawdowns(equity, metrics, figures_dir / "drawdowns.png"),
        plot_weights(max_sharpe_weights, risk_parity_weights, figures_dir / "weights_over_time.png"),
        plot_risk_decomposition(decomposition, figures_dir / "risk_decomposition.png"),
        plot_turnover_vs_cost(metrics, figures_dir / "turnover_vs_cost.png"),
    ]
    return paths
