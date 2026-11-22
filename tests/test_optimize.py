"""Optimizer correctness and constraint tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from posb.config import CONFIG
from posb.optimize import (
    closed_form_min_variance,
    efficient_frontier,
    equal_weight,
    max_sharpe,
    mean_variance_target,
    min_variance,
    numeric_unconstrained_min_variance,
    risk_contributions,
    risk_parity,
)


def _variance(weights: pd.Series, cov: pd.DataFrame) -> float:
    return float(weights @ cov @ weights)


@pytest.mark.parametrize("kind", ["min_variance", "max_sharpe", "risk_parity", "equal_weight"])
def test_weight_constraints(kind: str, cov_and_mu) -> None:
    cov, mu, _ = cov_and_mu
    if kind == "min_variance":
        weights = min_variance(cov)
    elif kind == "max_sharpe":
        weights = max_sharpe(mu, cov, rf=0.01)
    elif kind == "risk_parity":
        weights = risk_parity(cov)
    else:
        weights = equal_weight(list(cov.index))
    assert weights.sum() == pytest.approx(1.0, abs=1e-10)
    assert (weights >= -1e-12).all()
    assert weights.max() <= CONFIG.max_weight + 1e-9
    assert list(weights.index) == list(cov.index)


def test_numeric_unconstrained_min_variance_matches_closed_form(cov_and_mu) -> None:
    cov, _, _ = cov_and_mu
    closed = closed_form_min_variance(cov)
    numeric = numeric_unconstrained_min_variance(cov)
    assert np.allclose(numeric.to_numpy(), closed.to_numpy(), atol=1e-6)
    assert numeric.sum() == pytest.approx(1.0, abs=1e-8)


def test_min_variance_beats_equal_weight_and_max_sharpe(cov_and_mu) -> None:
    cov, mu, _ = cov_and_mu
    minimum = min_variance(cov)
    equal = equal_weight(list(cov.index))
    tangency = max_sharpe(mu, cov, rf=0.01)
    assert _variance(minimum, cov) <= _variance(equal, cov) + 1e-12
    assert _variance(minimum, cov) <= _variance(tangency, cov) + 1e-12


def test_risk_parity_equalises_risk_contributions(cov_and_mu) -> None:
    cov, _, _ = cov_and_mu
    weights = risk_parity(cov)
    contributions = risk_contributions(weights, cov)
    assert np.allclose(contributions.to_numpy(), 1.0 / len(cov), atol=1e-4)
    assert contributions.sum() == pytest.approx(1.0, abs=1e-10)
    assert (contributions >= -1e-12).all()


def test_max_sharpe_maximises_in_sample_sharpe(cov_and_mu) -> None:
    cov, mu, _ = cov_and_mu
    rf = 0.01
    candidates = {
        "max_sharpe": max_sharpe(mu, cov, rf=rf),
        "min_variance": min_variance(cov),
        "risk_parity": risk_parity(cov),
        "equal_weight": equal_weight(list(cov.index)),
    }
    scores = {
        name: float((w @ mu - rf) / np.sqrt(_variance(w, cov)))
        for name, w in candidates.items()
    }
    assert scores["max_sharpe"] >= max(scores.values()) - 1e-6


def test_mean_variance_target_hits_target(cov_and_mu) -> None:
    cov, mu, _ = cov_and_mu
    target = float(mu.median())
    weights = mean_variance_target(mu, cov, target)
    assert float(weights @ mu) == pytest.approx(target, abs=1e-5)
    assert weights.sum() == pytest.approx(1.0, abs=1e-10)
    assert weights.max() <= CONFIG.max_weight + 1e-9


def test_efficient_frontier_shape_and_monotonicity(cov_and_mu) -> None:
    cov, mu, _ = cov_and_mu
    frontier = efficient_frontier(mu, cov, n_points=15, rf=0.01)
    assert frontier.shape[0] == 15
    for column in ["target_return", "vol", "sharpe", *cov.index]:
        assert column in frontier.columns
    weight_cols = frontier[list(cov.index)]
    assert np.allclose(weight_cols.sum(axis=1), 1.0, atol=1e-8)
    assert frontier["vol"].iloc[0] <= frontier["vol"].min() + 1e-10
    assert frontier["target_return"].is_monotonic_increasing or (
        np.diff(frontier["target_return"].to_numpy()) >= -1e-8
    ).all()


def test_risk_contributions_sum_to_one(cov_and_mu) -> None:
    cov, _, _ = cov_and_mu
    weights = equal_weight(list(cov.index))
    contributions = risk_contributions(weights, cov)
    assert contributions.sum() == pytest.approx(1.0, abs=1e-10)


def test_infeasible_cap_raises(cov_and_mu) -> None:
    cov, mu, _ = cov_and_mu
    with pytest.raises(ValueError):
        min_variance(cov, max_weight=0.05)
    with pytest.raises(ValueError):
        max_sharpe(mu, cov, max_weight=0.05)


def test_equal_weight_requires_tickers() -> None:
    with pytest.raises(ValueError):
        equal_weight([])
