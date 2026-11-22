"""Tests for covariance estimation and the PSD projection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from posb.covariance import (
    condition_number,
    ledoit_wolf_shrinkage,
    nearest_psd,
    sample_cov,
)


def test_sample_cov_annualisation() -> None:
    rng = np.random.default_rng(5)
    returns = pd.DataFrame(rng.normal(0, 0.01, (300, 4)), columns=list("ABCD"))
    daily = sample_cov(returns, annualize=False)
    annual = sample_cov(returns, annualize=True)
    assert np.allclose(annual.to_numpy(), daily.to_numpy() * 252)
    assert list(annual.columns) == list("ABCD")


def test_shrinkage_intensity_and_conditioning(real_slice: pd.DataFrame) -> None:
    from posb.config import CONFIG

    panel = real_slice[list(CONFIG.universe)]
    sample = sample_cov(panel)
    shrunk, intensity = ledoit_wolf_shrinkage(panel)
    assert 0.0 < intensity < 1.0
    assert condition_number(shrunk) < condition_number(sample)
    assert np.allclose(shrunk.to_numpy(), shrunk.to_numpy().T)


def test_shrinkage_returns_annualised_covariance() -> None:
    rng = np.random.default_rng(9)
    returns = pd.DataFrame(rng.normal(0, 0.01, (400, 5)), columns=list("ABCDE"))
    shrunk, intensity = ledoit_wolf_shrinkage(returns)
    daily, _ = ledoit_wolf_shrinkage(returns, annualize=False)
    assert 0 < intensity < 1
    assert np.allclose(shrunk.to_numpy(), daily.to_numpy() * 252)


def test_shrinkage_requires_two_assets() -> None:
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError):
        ledoit_wolf_shrinkage(pd.DataFrame({"A": rng.normal(0, 0.01, 100)}))


def test_nearest_psd_clips_negative_eigenvalues() -> None:
    matrix = pd.DataFrame(
        [[1.0, 2.0], [2.0, 1.0]], index=["A", "B"], columns=["A", "B"]
    )
    fixed = nearest_psd(matrix)
    eigenvalues = np.linalg.eigvalsh(fixed.to_numpy())
    assert np.all(eigenvalues >= 0.0)
    assert list(fixed.columns) == ["A", "B"]


def test_nearest_psd_accepts_numpy() -> None:
    fixed = nearest_psd(np.array([[2.0, 3.0], [3.0, 2.0]]))
    assert np.all(np.linalg.eigvalsh(fixed.to_numpy()) >= 0.0)


def test_condition_number_on_singular_matrix() -> None:
    singular = pd.DataFrame([[1.0, 1.0], [1.0, 1.0]])
    assert condition_number(singular) == float("inf")
