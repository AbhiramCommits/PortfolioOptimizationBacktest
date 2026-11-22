"""Walk-forward engine, turnover, costs and lookahead tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from posb.backtest import (
    BacktestResult,
    assert_no_lookahead,
    first_live_date,
    make_strategy,
    rebalance_dates,
    run_backtest,
    run_buy_and_hold,
    run_static_mix,
)
from posb.config import CONFIG


def test_rebalance_dates_monthly_and_quarterly() -> None:
    index = pd.bdate_range("2020-01-01", "2020-12-31")
    monthly = rebalance_dates(index, "M")
    quarterly = rebalance_dates(index, "Q")
    assert len(monthly) == 12
    assert len(quarterly) == 4
    assert monthly[0] == pd.Timestamp("2020-01-31")
    assert monthly[-1] == pd.Timestamp("2020-12-31")
    assert list(quarterly) == [
        pd.Timestamp("2020-03-31"),
        pd.Timestamp("2020-06-30"),
        pd.Timestamp("2020-09-30"),
        pd.Timestamp("2020-12-31"),
    ]


def test_rebalance_dates_rejects_bad_frequency() -> None:
    with pytest.raises(ValueError):
        rebalance_dates(pd.bdate_range("2020-01-01", periods=10), "W")


def test_first_rebalance_has_full_lookback(synthetic_returns: pd.DataFrame) -> None:
    panel = synthetic_returns[list(CONFIG.universe)]
    start = first_live_date(panel, lookback_days=252, freq="M")
    assert panel.index.get_loc(start) >= 252


@pytest.mark.parametrize(
    "kind", ["min_variance", "max_sharpe", "risk_parity", "equal_weight"]
)
def test_no_lookahead_for_every_strategy(kind: str, synthetic_returns: pd.DataFrame) -> None:
    panel = synthetic_returns[list(CONFIG.universe)]
    strategy = make_strategy(kind, max_weight=CONFIG.max_weight, rf=0.0)
    weights = assert_no_lookahead(
        panel,
        strategy,
        panel.index[400],
        lookback_days=252,
        max_weight=CONFIG.max_weight,
    )
    assert weights.sum() == pytest.approx(1.0, abs=1e-10)


def test_costs_are_monotone_in_bps_and_net_below_gross(
    synthetic_returns: pd.DataFrame,
) -> None:
    panel = synthetic_returns[list(CONFIG.universe)]
    start = first_live_date(panel, lookback_days=252, freq="M")
    strategy = make_strategy("equal_weight", max_weight=CONFIG.max_weight)
    runs = {
        bps: run_backtest(
            panel,
            strategy,
            lookback_days=252,
            freq="M",
            cost_bps=bps,
            max_weight=CONFIG.max_weight,
            start=start,
            name=f"ew_{bps}",
        )
        for bps in (0.0, 5.0, 10.0)
    }
    totals = {bps: float(run.costs.sum()) for bps, run in runs.items()}
    assert totals[0.0] == 0.0
    assert totals[0.0] < totals[5.0] < totals[10.0]
    for run in runs.values():
        assert (run.net_returns <= run.gross_returns + 1e-15).all()
    assert np.allclose(
        runs[0.0].net_returns.to_numpy(), runs[0.0].gross_returns.to_numpy()
    )


def test_initial_cost_and_turnover_hand_calculation() -> None:
    index = pd.bdate_range("2021-01-04", periods=80)
    returns = pd.DataFrame({"A": np.full(80, 0.001)}, index=index)

    def strategy(_window: pd.DataFrame) -> pd.Series:
        return pd.Series({"A": 1.0})

    result = run_backtest(
        returns,
        strategy,
        lookback_days=30,
        freq="Q",
        cost_bps=10.0,
        max_weight=1.0,
        name="single",
    )
    assert result.turnover.iloc[0] == pytest.approx(0.5)
    assert result.costs.sum() == pytest.approx(0.001)
    assert result.net_returns.iloc[0] == pytest.approx(
        result.gross_returns.iloc[0] - 0.001
    )


def test_backtest_result_metrics_and_equity(synthetic_returns: pd.DataFrame) -> None:
    panel = synthetic_returns[list(CONFIG.universe)]
    result = run_backtest(
        panel,
        make_strategy("risk_parity", max_weight=CONFIG.max_weight),
        lookback_days=252,
        freq="Q",
        cost_bps=10.0,
        max_weight=CONFIG.max_weight,
        name="rp",
        rf=0.02,
    )
    assert isinstance(result, BacktestResult)
    assert set(result.metrics) >= {
        "cagr",
        "ann_vol",
        "sharpe",
        "sortino",
        "max_drawdown",
        "calmar",
        "best_month",
        "worst_month",
        "hit_rate",
        "avg_annual_turnover",
        "annual_cost_drag_bps",
        "num_rebalances",
    }
    assert result.metrics["annual_cost_drag_bps"] > 0
    assert np.isfinite(result.equity_curve.iloc[-1])
    assert (result.weight_history.sum(axis=1) - 1.0).abs().max() < 1e-8
    assert (result.weight_history.to_numpy() <= CONFIG.max_weight + 1e-8).all()


def test_buy_and_hold_charges_one_initial_trade(synthetic_returns: pd.DataFrame) -> None:
    start = synthetic_returns.index[300]
    result = run_buy_and_hold(
        synthetic_returns, "SPY", start=start, cost_bps=10.0, name="spy"
    )
    assert result.turnover.iloc[0] == pytest.approx(0.5)
    assert result.costs.sum() == pytest.approx(0.001)
    assert result.weight_history["SPY"].iloc[0] == pytest.approx(1.0)
    assert len(result.turnover) == 1


def test_static_mix_rebalances_quarterly(synthetic_returns: pd.DataFrame) -> None:
    start = synthetic_returns.index[300]
    result = run_static_mix(
        synthetic_returns,
        {"SPY": 0.6, "IEF": 0.4},
        start=start,
        freq="Q",
        cost_bps=10.0,
        name="sixty_forty",
    )
    assert result.weight_history["SPY"].iloc[0] == pytest.approx(0.6)
    assert result.weight_history["IEF"].iloc[0] == pytest.approx(0.4)
    assert len(result.turnover) > 1


def test_start_validation(synthetic_returns: pd.DataFrame) -> None:
    panel = synthetic_returns[list(CONFIG.universe)]
    strategy = make_strategy("equal_weight")
    with pytest.raises(ValueError, match="lookback"):
        run_backtest(panel, strategy, lookback_days=252, start=panel.index[10])
    with pytest.raises(ValueError, match="trading date"):
        run_backtest(
            panel,
            strategy,
            lookback_days=252,
            start=panel.index[300] + pd.Timedelta(hours=1),
        )


def test_unknown_strategy_kind() -> None:
    with pytest.raises(ValueError, match="unknown strategy"):
        make_strategy("magic")
