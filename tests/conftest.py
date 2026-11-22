"""Shared test fixtures: deterministic synthetic panel and a real-data slice."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from posb.config import CONFIG


def make_synthetic_returns(n: int = 1100, seed: int = 7) -> pd.DataFrame:
    """Seeded factor-structured daily returns for the 12 ETFs plus BIL."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2015-01-02", periods=n)
    market = rng.normal(0.00030, 0.0090, n)
    loadings = np.linspace(0.45, 1.35, len(CONFIG.universe))
    idiosyncratic = rng.normal(0.0, 0.0065, (n, len(CONFIG.universe)))
    returns = 0.00012 + market[:, None] * loadings + idiosyncratic
    frame = pd.DataFrame(returns, index=index, columns=list(CONFIG.universe))
    frame[CONFIG.risk_free_proxy] = rng.normal(0.00008, 0.00002, n)
    return frame


@pytest.fixture(scope="session")
def synthetic_returns() -> pd.DataFrame:
    """1100 rows of seeded synthetic daily returns (reproducible)."""
    return make_synthetic_returns()


@pytest.fixture(scope="session")
def real_returns() -> pd.DataFrame:
    """Full cached real return panel (no network access required)."""
    from posb.data import load_returns

    return load_returns()


@pytest.fixture(scope="session")
def real_slice(real_returns: pd.DataFrame) -> pd.DataFrame:
    """The most recent 500 rows of the cached real data."""
    return real_returns.iloc[-500:].copy()


@pytest.fixture(scope="session")
def cov_and_mu(synthetic_returns: pd.DataFrame):
    """Shrunk covariance and annualised mean of the synthetic universe."""
    from posb.covariance import ledoit_wolf_shrinkage

    panel = synthetic_returns[list(CONFIG.universe)]
    cov, intensity = ledoit_wolf_shrinkage(panel)
    mu = panel.mean() * CONFIG.trading_days
    return cov, mu, intensity
