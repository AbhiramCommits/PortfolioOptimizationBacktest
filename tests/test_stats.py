"""Tests for the pure statistical helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from posb.stats import (
    annualize_return,
    annualize_vol,
    calmar,
    hit_rate,
    max_drawdown,
    monthly_returns,
    newey_west_tstat,
    rolling_beta,
    sharpe,
    sortino,
    turnover,
)


def test_annualized_return_matches_hand_calculation() -> None:
    returns = pd.Series([0.01, -0.02, 0.03])
    growth = 1.01 * 0.98 * 1.03
    expected = growth ** (252 / 3) - 1.0
    assert annualize_return(returns) == pytest.approx(expected, rel=1e-12)


def test_annualized_volatility_matches_hand_calculation() -> None:
    returns = pd.Series([0.01, -0.02, 0.03])
    expected = np.std(returns, ddof=1) * np.sqrt(252)
    assert annualize_vol(returns) == pytest.approx(expected, rel=1e-12)


def test_sharpe_matches_hand_calculation() -> None:
    returns = pd.Series([0.01, -0.02, 0.03])
    expected = (annualize_return(returns) - 0.02) / annualize_vol(returns)
    assert sharpe(returns, rf=0.02) == pytest.approx(expected, rel=1e-12)


def test_sortino_is_finite_and_penalises_downside() -> None:
    returns = pd.Series([0.01, -0.02, 0.03, -0.01])
    assert np.isfinite(sortino(returns))
    assert sortino(returns) > 0


def test_max_drawdown_hand_calculation() -> None:
    returns = pd.Series([0.10, -0.20, 0.05])
    assert max_drawdown(returns) == pytest.approx(-0.20)


def test_calmar_hand_calculation() -> None:
    returns = pd.Series([0.10, -0.20, 0.05])
    expected = annualize_return(returns) / 0.20
    assert calmar(returns) == pytest.approx(expected, rel=1e-12)


def test_turnover_is_half_l1_distance() -> None:
    previous = pd.Series({"A": 0.5, "B": 0.5})
    new = pd.Series({"A": 0.7, "B": 0.3})
    assert turnover(previous, new) == pytest.approx(0.2)


def test_rolling_beta_recovers_exact_slope() -> None:
    rng = np.random.default_rng(3)
    benchmark = pd.Series(rng.normal(0, 0.01, 400))
    asset = 2.5 * benchmark
    beta = rolling_beta(asset, benchmark, window=100).dropna()
    assert np.allclose(beta, 2.5, atol=1e-9)


def test_newey_west_tstat_on_positive_mean() -> None:
    rng = np.random.default_rng(11)
    series = pd.Series(rng.normal(0.001, 0.01, 800))
    tstat = newey_west_tstat(series, lags=5)
    assert np.isfinite(tstat)
    assert tstat > 0
    assert np.isnan(newey_west_tstat(pd.Series([0.01, 0.01, 0.01]), lags=1))


def test_monthly_returns_and_hit_rate() -> None:
    index = pd.bdate_range("2021-01-01", periods=63)
    returns = pd.Series(0.001, index=index)
    monthly = monthly_returns(returns)
    assert len(monthly) == 3
    counts = pd.Series(index, index=index).groupby(index.to_period("M")).size()
    expected = (1.001 ** counts.to_numpy()) - 1.0
    assert np.allclose(monthly.to_numpy(), expected)
    assert hit_rate(returns) == 1.0
