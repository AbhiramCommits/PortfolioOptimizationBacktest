"""Run every walk-forward strategy and both benchmarks.

Usage: ``python -m posb.run_backtests``.  Writes
``results/backtest_metrics.csv``, ``results/equity_curves.csv``,
``results/turnover.csv`` and ``results/weights_<strategy>.csv``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .backtest import (
    BacktestResult,
    first_live_date,
    make_strategy,
    run_backtest,
    run_buy_and_hold,
    run_static_mix,
)
from .config import CONFIG
from .data import load_returns

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STRATEGIES = ("min_variance", "max_sharpe", "risk_parity", "equal_weight")
FREQUENCIES = ("M", "Q")


def run_all(
    returns: pd.DataFrame,
    start: pd.Timestamp | None = None,
    cost_bps: float = CONFIG.cost_bps,
    lookback_days: int = CONFIG.lookback_days,
    seed: int | None = None,  # accepted for the CLI contract; the engine is deterministic
    write: bool = True,
) -> dict[str, BacktestResult]:
    """Run the full strategy grid and benchmarks; return results by name."""
    del seed  # deterministic by construction; kept for a uniform CLI signature
    equity = returns[list(CONFIG.universe)].dropna()
    if start is None:
        start = first_live_date(equity, lookback_days, "M")
    start = pd.Timestamp(start)
    rf = float(returns.loc[start:, CONFIG.risk_free_proxy].mean() * CONFIG.trading_days)

    results: dict[str, BacktestResult] = {}
    for freq in FREQUENCIES:
        for kind in STRATEGIES:
            name = f"{kind}_{freq}"
            strategy = make_strategy(kind, max_weight=CONFIG.max_weight, rf=0.0)
            results[name] = run_backtest(
                equity,
                strategy,
                lookback_days=lookback_days,
                freq=freq,
                cost_bps=cost_bps,
                max_weight=CONFIG.max_weight,
                name=name,
                rf=rf,
                start=start,
            )

    results["spy_buy_hold"] = run_buy_and_hold(
        returns,
        "SPY",
        start=start,
        cost_bps=cost_bps,
        name="spy_buy_hold",
        rf=rf,
    )
    results["sixty_forty"] = run_static_mix(
        returns,
        {"SPY": 0.60, "IEF": 0.40},
        start=start,
        freq="Q",
        cost_bps=cost_bps,
        name="sixty_forty",
        rf=rf,
    )

    if write:
        write_outputs(results, start)
    return results


def write_outputs(results: dict[str, BacktestResult], start: pd.Timestamp) -> None:
    """Persist metrics, equity curves, turnover and weight histories."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame({name: res.metrics for name, res in results.items()}).T
    metrics.index.name = "strategy"
    metrics["start"] = results[next(iter(results))].net_returns.index.min().date().isoformat()
    metrics["end"] = results[next(iter(results))].net_returns.index.max().date().isoformat()
    metrics.to_csv(RESULTS / "backtest_metrics.csv")

    equity = pd.concat(
        {name: res.net_returns for name, res in results.items()}, axis=1
    ).sort_index()
    equity.index.name = "date"
    equity.to_csv(RESULTS / "equity_curves.csv")

    turnover = pd.concat(
        {name: res.turnover for name, res in results.items()}, axis=1
    ).sort_index()
    turnover.index.name = "date"
    turnover.to_csv(RESULTS / "turnover.csv")

    for name, res in results.items():
        weights = res.weight_history.copy()
        weights.index.name = "date"
        weights.to_csv(RESULTS / f"weights_{name}.csv")


def metrics_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Compact metrics view for stdout."""
    cols = [
        "cagr",
        "ann_vol",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "avg_annual_turnover",
        "annual_cost_drag_bps",
    ]
    table = pd.DataFrame({name: res.metrics for name, res in results.items()}).T
    return table[cols]


def main() -> None:
    """CLI entry point."""
    returns = load_returns()
    results = run_all(returns)
    table = metrics_table(results)
    print("\nWalk-forward backtest metrics (net of costs):")
    print(table.round(4).to_string())

    monthly = [n for n in results if n.endswith("_M")]
    quarterly = [n for n in results if n.endswith("_Q") and n not in {"sixty_forty"}]
    print("\nAnnual cost drag (bps):")
    for name in [*monthly, *quarterly, "spy_buy_hold", "sixty_forty"]:
        print(f"  {name:20s} {results[name].metrics['annual_cost_drag_bps']:8.2f}")
    min_drag = min(r.metrics["annual_cost_drag_bps"] for r in results.values())
    if min_drag <= 0:
        raise RuntimeError("cost drag must be strictly positive for every strategy")
    print("\nAll cost drags are strictly positive.")
    for kind in STRATEGIES:
        m = results[f"{kind}_M"].metrics["annual_cost_drag_bps"]
        q = results[f"{kind}_Q"].metrics["annual_cost_drag_bps"]
        flag = "OK" if m > q else "WARNING"
        print(f"  {kind:14s} monthly {m:7.2f} bps vs quarterly {q:7.2f} bps [{flag}]")

    print(f"\nWrote results to {RESULTS}")


if __name__ == "__main__":
    main()
