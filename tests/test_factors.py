"""Factor construction, OLS inference and decomposition tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from posb.config import CONFIG
from posb.factors import (
    asset_level_decomposition,
    build_factors,
    factor_regression,
    rolling_betas,
)


def test_build_factors_columns_and_no_nan(synthetic_returns: pd.DataFrame) -> None:
    factors = build_factors(synthetic_returns)
    assert list(factors.columns) == [
        "MKT",
        "SIZE",
        "INTL",
        "DURATION",
        "CREDIT",
        "COMMOD",
        "MOM",
    ]
    assert not factors.isna().any().any()
    assert len(factors) > 500
    assert factors["MOM"].abs().max() <= 1.0


def test_momentum_does_not_use_future_data(synthetic_returns: pd.DataFrame) -> None:
    full = build_factors(synthetic_returns)
    truncated = build_factors(synthetic_returns.iloc[:700])
    common = full.index.intersection(truncated.index)
    assert len(common) > 300
    assert np.allclose(
        full.loc[common, "MOM"].to_numpy(),
        truncated.loc[common, "MOM"].to_numpy(),
        atol=1e-12,
    )


def test_build_factors_requires_inputs(synthetic_returns: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing factor inputs"):
        build_factors(synthetic_returns.drop(columns=["HYG"]))


def test_single_factor_beta_matches_polyfit(synthetic_returns: pd.DataFrame) -> None:
    factors = build_factors(synthetic_returns)
    rng = np.random.default_rng(21)
    y = 0.0002 + 1.5 * factors["MKT"] + rng.normal(0, 0.0004, len(factors))
    regression = factor_regression(y, factors[["MKT"]])
    slope, _intercept = np.polyfit(factors["MKT"].to_numpy(), y.to_numpy(), 1)
    assert regression["betas"]["MKT"] == pytest.approx(slope, abs=1e-10)
    assert abs(regression["betas"]["MKT"] - 1.5) < 0.02


def test_variance_shares_sum_to_one(synthetic_returns: pd.DataFrame) -> None:
    factors = build_factors(synthetic_returns)
    portfolio = synthetic_returns[list(CONFIG.universe)].mean(axis=1)
    regression = factor_regression(portfolio, factors)
    shares = regression["systematic_share"] + regression["idio_share"]
    assert shares == pytest.approx(1.0, abs=1e-10)
    assert 0.0 <= regression["r2"] <= 1.0
    assert np.isfinite(regression["alpha_tstat"])
    assert np.isfinite(regression["tstats"]).all()
    assert regression["n_obs"] == len(factors)


def test_rolling_betas_shape(synthetic_returns: pd.DataFrame) -> None:
    factors = build_factors(synthetic_returns)
    portfolio = synthetic_returns[list(CONFIG.universe)].mean(axis=1)
    betas = rolling_betas(portfolio, factors, window=252)
    assert betas.shape[1] == len(factors.columns)
    assert len(betas) > 100
    assert not betas.isna().any().any()


def test_asset_level_decomposition(synthetic_returns: pd.DataFrame) -> None:
    factors = build_factors(synthetic_returns)
    assets = asset_level_decomposition(
        synthetic_returns[["SPY", "TLT", "GLD"]], factors
    )
    assert set(assets.index) == {"SPY", "TLT", "GLD"}
    shares = assets["systematic_share"].astype(float) + assets["idio_share"].astype(float)
    assert np.allclose(shares, 1.0, atol=1e-10)
    assert "beta_MKT" in assets.columns


def test_regression_rejects_tiny_sample(synthetic_returns: pd.DataFrame) -> None:
    factors = build_factors(synthetic_returns)
    with pytest.raises(ValueError, match="not enough"):
        factor_regression(synthetic_returns["SPY"].iloc[:5], factors)
