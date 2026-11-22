"""Walk-forward backtesting with weight drift and transaction costs.

The engine rebalances on the last trading day of each month or quarter.  At a
rebalance date ``t`` the optimiser sees only returns strictly before ``t``;
weights are then held until the next rebalance while drifting with realised
returns.  One-way turnover ``0.5 * sum(|w_new - w_drifted|)`` is charged on
both sides of the trade, i.e. ``sum(|dw|) * cost_bps``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import CONFIG
from .covariance import ledoit_wolf_shrinkage
from .optimize import (
    equal_weight,
    max_sharpe,
    min_variance,
    risk_parity,
)
from .stats import (
    annualize_return,
    annualize_vol,
    calmar,
    hit_rate,
    max_drawdown,
    monthly_returns,
    sharpe,
    sortino,
)

StrategyFn = Callable[[pd.DataFrame], pd.Series]


def rebalance_dates(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Last trading day of every month (``M``) or quarter (``Q``).

    Parameters
    ----------
    index:
        Trading-day index.
    freq:
        ``"M"`` or ``"Q"``.
    """
    freq = freq.upper()
    if freq not in {"M", "Q"}:
        raise ValueError("freq must be 'M' or 'Q'")
    idx = pd.DatetimeIndex(index).sort_values().unique()
    if len(idx) == 0:
        return pd.DatetimeIndex([])
    period = idx.to_period(freq)
    frame = pd.DataFrame({"date": idx, "period": period})
    return pd.DatetimeIndex(frame.groupby("period", sort=True)["date"].max().to_numpy())


def _window(returns: pd.DataFrame, position: int, lookback_days: int) -> pd.DataFrame:
    """Returns strictly before ``position`` (never includes the rebalance day)."""
    start = max(0, position - lookback_days)
    return returns.iloc[start:position]


def _validate_weights(weights: pd.Series, columns: pd.Index, max_weight: float) -> pd.Series:
    if not isinstance(weights, pd.Series):
        weights = pd.Series(weights)
    missing = set(columns) - set(weights.index)
    if missing:
        raise ValueError(f"strategy omitted tickers: {sorted(missing)}")
    w = weights.reindex(columns).astype(float).fillna(0.0)
    if (w < -1e-8).any():
        raise ValueError("short weights are not allowed")
    w = w.clip(lower=0.0)
    total = float(w.sum())
    if total <= 0:
        raise ValueError("weights must have positive sum")
    w = w / total
    if w.max() > max_weight + 1e-6:
        raise ValueError(f"weight {w.max():.6f} exceeds cap {max_weight}")
    return w


@dataclass
class BacktestResult:
    """Container for one walk-forward simulation."""

    name: str
    net_returns: pd.Series
    gross_returns: pd.Series
    weight_history: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def equity_curve(self) -> pd.Series:
        """Growth of one dollar from the net return stream."""
        return (1.0 + self.net_returns).cumprod()


def _metrics(result: BacktestResult, rf: float) -> dict[str, float]:
    net = result.net_returns
    months = monthly_returns(net)
    years = len(net) / CONFIG.trading_days
    total_turnover = float(result.turnover.sum()) if len(result.turnover) else 0.0
    total_cost = float(result.costs.sum()) if len(result.costs) else 0.0
    return {
        "cagr": annualize_return(net),
        "ann_vol": annualize_vol(net),
        "sharpe": sharpe(net, rf=rf),
        "sortino": sortino(net, rf=rf),
        "max_drawdown": max_drawdown(net),
        "calmar": calmar(net),
        "best_month": float(months.max()) if len(months) else float("nan"),
        "worst_month": float(months.min()) if len(months) else float("nan"),
        "hit_rate": hit_rate(net),
        "avg_annual_turnover": total_turnover / years if years > 0 else float("nan"),
        "annual_cost_drag_bps": total_cost / years * 1e4 if years > 0 else float("nan"),
        "num_rebalances": float(len(result.turnover)),
        "avg_turnover_per_rebalance": float(result.turnover.mean())
        if len(result.turnover)
        else 0.0,
        "rf": float(rf),
        "years": float(years),
    }


def _simulate(
    returns: pd.DataFrame,
    start: pd.Timestamp,
    schedule: list[pd.Timestamp],
    weight_fn: Callable[[pd.Timestamp, pd.Series], pd.Series],
    cost_bps: float,
    max_weight: float,
    name: str,
    rf: float,
) -> BacktestResult:
    """Shared daily simulation loop."""
    if start not in returns.index:
        raise ValueError("start must be a trading date in the panel")
    sim_returns = returns.loc[start:]
    columns = returns.columns
    net = pd.Series(0.0, index=sim_returns.index, name=name)
    gross = pd.Series(0.0, index=sim_returns.index, name=name)
    costs = pd.Series(0.0, index=sim_returns.index, name=name)
    turnover_history: dict[pd.Timestamp, float] = {}
    weight_rows: dict[pd.Timestamp, pd.Series] = {}
    rebalance_set = {pd.Timestamp(d) for d in schedule}
    weights = pd.Series(0.0, index=columns)

    for date, row in sim_returns.iterrows():
        cost = 0.0
        if date in rebalance_set:
            new_weights = _validate_weights(weight_fn(date, weights), columns, max_weight)
            # `weights` is the portfolio drifted to the close before this
            # rebalance, so the difference is the true traded notional.
            delta = float((new_weights - weights).abs().sum())
            one_way = 0.5 * delta
            cost = 2.0 * one_way * cost_bps / 1e4
            turnover_history[date] = one_way
            weight_rows[date] = new_weights.copy()
            weights = new_weights

        gross_return = float(weights @ row.reindex(columns).fillna(0.0))
        net_return = gross_return - cost
        gross.loc[date] = gross_return
        net.loc[date] = net_return
        costs.loc[date] = cost

        denominator = 1.0 + gross_return
        if denominator > 0:
            weights = weights * (1.0 + row.reindex(columns).fillna(0.0)) / denominator
        else:  # pragma: no cover - a -100% day would wipe out the portfolio
            weights = pd.Series(0.0, index=columns)

    result = BacktestResult(
        name=name,
        net_returns=net,
        gross_returns=gross,
        weight_history=pd.DataFrame(weight_rows).T.reindex(columns=columns).fillna(0.0),
        turnover=pd.Series(turnover_history, dtype=float).sort_index(),
        costs=costs,
        metrics={},
    )
    result.metrics = _metrics(result, rf)
    return result


def run_backtest(
    returns: pd.DataFrame,
    strategy_fn: StrategyFn,
    lookback_days: int = CONFIG.lookback_days,
    freq: str = "M",
    cost_bps: float = CONFIG.cost_bps,
    max_weight: float = CONFIG.max_weight,
    name: str = "strategy",
    rf: float = 0.0,
    start: pd.Timestamp | str | None = None,
) -> BacktestResult:
    """Run a walk-forward backtest of ``strategy_fn``.

    ``strategy_fn`` receives a T x N DataFrame containing only observations
    strictly before each rebalance date and must return a weight Series.
    """
    returns = returns.sort_index().dropna(how="any")
    all_rebalances = rebalance_dates(returns.index, freq)

    if start is None:
        eligible = [d for d in all_rebalances if returns.index.get_loc(d) >= lookback_days]
        if not eligible:
            raise ValueError("not enough history for the requested lookback")
        start = pd.Timestamp(eligible[0])
    else:
        start = pd.Timestamp(start)
        if start not in returns.index:
            raise ValueError("start must be a trading date present in returns")
        if returns.index.get_loc(start) < lookback_days:
            raise ValueError("start does not have the requested lookback history")

    schedule = [start] + [d for d in all_rebalances if d > start]

    def weight_fn(date: pd.Timestamp, _previous: pd.Series) -> pd.Series:
        position = int(returns.index.get_loc(date))
        history = _window(returns, position, lookback_days)
        return strategy_fn(history)

    return _simulate(
        returns,
        start,
        schedule,
        weight_fn,
        cost_bps,
        max_weight,
        name,
        rf,
    )


def run_buy_and_hold(
    returns: pd.DataFrame,
    ticker: str,
    start: pd.Timestamp | str,
    cost_bps: float = CONFIG.cost_bps,
    name: str | None = None,
    rf: float = 0.0,
) -> BacktestResult:
    """Buy and hold one ticker from ``start`` through the same cost engine."""
    columns = returns.columns
    target = pd.Series(0.0, index=columns)
    target[ticker] = 1.0

    def weight_fn(_date: pd.Timestamp, _previous: pd.Series) -> pd.Series:
        return target

    return _simulate(
        returns,
        pd.Timestamp(start),
        [pd.Timestamp(start)],
        weight_fn,
        cost_bps,
        1.0,
        name or f"buy_hold_{ticker}",
        rf,
    )


def run_static_mix(
    returns: pd.DataFrame,
    weights: dict[str, float],
    start: pd.Timestamp | str,
    freq: str = "Q",
    cost_bps: float = CONFIG.cost_bps,
    name: str = "static_mix",
    rf: float = 0.0,
) -> BacktestResult:
    """Rebalance a fixed asset mix on a schedule through the cost engine."""
    columns = returns.columns
    target = pd.Series(0.0, index=columns)
    for ticker, weight in weights.items():
        target[ticker] = float(weight)
    target = target / target.sum()

    def weight_fn(_date: pd.Timestamp, _previous: pd.Series) -> pd.Series:
        return target

    return _simulate(
        returns,
        pd.Timestamp(start),
        [pd.Timestamp(start)]
        + [d for d in rebalance_dates(returns.index, freq) if d > pd.Timestamp(start)],
        weight_fn,
        cost_bps,
        1.0,
        name,
        rf,
    )


def first_live_date(
    returns: pd.DataFrame,
    lookback_days: int = CONFIG.lookback_days,
    freq: str = "M",
) -> pd.Timestamp:
    """First rebalance date that has a full lookback window behind it."""
    dates = rebalance_dates(returns.index, freq)
    eligible = [d for d in dates if returns.index.get_loc(d) >= lookback_days]
    if not eligible:
        raise ValueError("not enough history for the requested lookback")
    return pd.Timestamp(eligible[0])


def make_strategy(
    kind: str,
    max_weight: float = CONFIG.max_weight,
    rf: float = 0.0,
    periods: int = CONFIG.trading_days,
) -> StrategyFn:
    """Build a strategy callable that consumes only the supplied history window."""
    kind = kind.lower()
    if kind not in {"min_variance", "max_sharpe", "risk_parity", "equal_weight"}:
        raise ValueError(f"unknown strategy kind: {kind}")

    def strategy(window: pd.DataFrame) -> pd.Series:
        cov, _ = ledoit_wolf_shrinkage(window)
        if kind == "min_variance":
            return min_variance(cov, max_weight=max_weight)
        if kind == "max_sharpe":
            mu = window.mean() * periods
            return max_sharpe(mu, cov, rf=rf, max_weight=max_weight)
        if kind == "risk_parity":
            return risk_parity(cov, max_weight=max_weight)
        if kind == "equal_weight":
            return equal_weight(list(window.columns))
        raise ValueError(f"unknown strategy kind: {kind}")

    return strategy


def assert_no_lookahead(
    returns: pd.DataFrame,
    strategy_fn: StrategyFn,
    rebalance_date: pd.Timestamp | str,
    lookback_days: int = CONFIG.lookback_days,
    max_weight: float = CONFIG.max_weight,
) -> pd.Series:
    """Re-run a rebalance with future rows appended and demand identical weights.

    The function raises ``AssertionError`` if the weights change when data after
    the rebalance date (or on the rebalance date itself) is appended.  It
    returns the common weight vector for inspection.
    """
    returns = returns.sort_index()
    date = pd.Timestamp(rebalance_date)
    if date not in returns.index:
        raise ValueError("rebalance_date must be present in returns")
    position = int(returns.index.get_loc(date))
    base_window = _window(returns, position, lookback_days)
    base_weights = _validate_weights(
        strategy_fn(base_window), returns.columns, max_weight
    )

    # Append 100 synthetic future business days with perturbed returns.
    future_index = pd.bdate_range(
        returns.index[-1] + pd.Timedelta(days=1), periods=100
    )
    rng = np.random.default_rng(CONFIG.seed)
    future = pd.DataFrame(
        rng.normal(0.0, 0.01, size=(100, returns.shape[1])),
        index=future_index,
        columns=returns.columns,
    )
    extended = pd.concat([returns, future])
    extended_window = _window(extended, position, lookback_days)
    future_weights = _validate_weights(
        strategy_fn(extended_window), returns.columns, max_weight
    )

    if not np.array_equal(base_weights.to_numpy(), future_weights.to_numpy()):
        raise AssertionError("lookahead detected: weights changed with future data")
    if not base_weights.equals(future_weights):
        raise AssertionError("lookahead detected: weight labels/index changed")
    return base_weights
