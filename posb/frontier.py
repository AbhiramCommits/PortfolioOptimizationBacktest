"""Full-sample efficient frontier and static portfolio construction.

Run with ``python -m posb.frontier``.  Outputs
``results/frontier.csv`` and ``results/static_portfolios.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG
from .covariance import ledoit_wolf_shrinkage
from .data import load_returns
from .optimize import (
    efficient_frontier,
    equal_weight,
    max_sharpe,
    min_variance,
    risk_contributions,
    risk_parity,
)
from .stats import sharpe

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def build_static_portfolios(
    returns: pd.DataFrame,
    universe: tuple[str, ...] = CONFIG.universe,
    rf: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Fit the full-sample frontier; return (frontier, static portfolios, rf)."""
    panel = returns[list(universe)].dropna()
    mu = panel.mean() * CONFIG.trading_days
    cov, intensity = ledoit_wolf_shrinkage(panel)
    if rf is None:
        rf = float(returns[CONFIG.risk_free_proxy].mean() * CONFIG.trading_days)

    strategies = {
        "min_variance": min_variance(cov, max_weight=CONFIG.max_weight),
        "max_sharpe": max_sharpe(mu, cov, rf=rf, max_weight=CONFIG.max_weight),
        "risk_parity": risk_parity(cov, max_weight=CONFIG.max_weight),
        "equal_weight": equal_weight(list(universe)),
    }

    rows = {}
    for name, weights in strategies.items():
        expected = float(weights @ mu)
        variance = float(weights @ cov @ weights)
        vol = float(np.sqrt(max(variance, 0.0)))
        rows[name] = {
            **weights.to_dict(),
            "ann_return": expected,
            "ann_vol": vol,
            "sharpe": float((expected - rf) / vol) if vol > 0 else np.nan,
            "cov_shrinkage": intensity,
        }
    static = pd.DataFrame(rows).T
    static.index.name = "strategy"

    frontier = efficient_frontier(
        mu, cov, n_points=50, rf=rf, max_weight=CONFIG.max_weight
    )
    return frontier, static, rf


def print_report(static: pd.DataFrame, intensity: float) -> None:
    """Print weights and annualised statistics for the four static portfolios."""
    print(f"Ledoit-Wolf constant-correlation shrinkage intensity: {intensity:.4f}")
    weights = static[list(CONFIG.universe)]
    print("\nStatic full-sample weights (row sums = 1):")
    print(weights.round(4).to_string())
    print("\nAnnualised statistics:")
    print(static[["ann_return", "ann_vol", "sharpe"]].round(4).to_string())


def main() -> None:
    """CLI entry point for the static frontier analysis."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    returns = load_returns()
    frontier, static, rf = build_static_portfolios(returns, rf=None)
    print_report(static, float(static["cov_shrinkage"].iloc[0]))
    print(f"Risk-free proxy ({CONFIG.risk_free_proxy}) annualised return: {rf:.4f}")
    print("\nRisk contributions (share of portfolio variance):")
    panel = returns[list(CONFIG.universe)]
    cov, _ = ledoit_wolf_shrinkage(panel)
    for name in static.index:
        weights = static.loc[name, list(CONFIG.universe)].astype(float)
        rc = risk_contributions(weights, cov)
        print(f"  {name:14s} min={rc.min():.4f} max={rc.max():.4f}")

    frontier.to_csv(RESULTS / "frontier.csv", index=False)
    static.to_csv(RESULTS / "static_portfolios.csv")
    print(f"\nWrote {RESULTS / 'frontier.csv'} and {RESULTS / 'static_portfolios.csv'}")

    best = static["sharpe"].astype(float).idxmax()
    print(f"Highest in-sample Sharpe: {best} ({float(static.loc[best, 'sharpe']):.4f})")


if __name__ == "__main__":
    main()
