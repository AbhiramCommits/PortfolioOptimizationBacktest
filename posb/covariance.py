"""Covariance estimators used by the optimisers.

Three estimators are provided:

* the plain sample covariance,
* a Ledoit-Wolf style shrinkage estimator toward a constant-correlation
  target, implemented directly with NumPy (no scikit-learn), and
* an eigenvalue-clipping projection onto the PSD cone so SLSQP never receives
  an indefinite matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_frame(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if clean.shape[0] < 2:
        raise ValueError("need at least two complete return observations")
    return clean


def sample_cov(returns: pd.DataFrame, annualize: bool = True, periods: int = 252) -> pd.DataFrame:
    """Sample covariance matrix of daily returns.

    Parameters
    ----------
    returns:
        T x N DataFrame of simple returns.
    annualize:
        Multiply the daily covariance by ``periods`` when True.
    periods:
        Annualisation factor (252 for daily data).
    """
    clean = _as_frame(returns)
    cov = clean.cov().to_numpy()  # ddof=1
    if annualize:
        cov = cov * periods
    return pd.DataFrame(cov, index=clean.columns, columns=clean.columns)


def ledoit_wolf_shrinkage(
    returns: pd.DataFrame, annualize: bool = True, periods: int = 252
) -> tuple[pd.DataFrame, float]:
    """Shrink the sample covariance toward a constant-correlation target.

    The intensity follows the Ledoit-Wolf (2003) constant-correlation
    estimator.  With :math:`S` the sample covariance, :math:`F` the target and
    :math:`\\hat\\kappa = (\\pi - \\rho)/\\gamma`, the shrinkage intensity is
    ``clip(kappa / T, 0, 1)`` and the estimate is
    ``(1 - delta) S + delta F``.

    Returns
    -------
    (cov, intensity):
        Annualised shrunk covariance DataFrame and the estimated intensity.
    """
    clean = _as_frame(returns)
    x = clean.to_numpy(dtype=float)
    t, n = x.shape
    if n < 2:
        raise ValueError("shrinkage requires at least two assets")

    xc = x - x.mean(axis=0)
    sample = xc.T @ xc / t  # MLE covariance (ddof=0) for the LW formula
    var = np.diag(sample).copy()
    sd = np.sqrt(np.maximum(var, 0.0))
    if np.any(sd == 0):
        raise ValueError("cannot shrink a covariance with a zero-variance asset")

    corr = sample / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    rbar = float((corr.sum() - n) / (n * (n - 1)))
    rbar = float(np.clip(rbar, -0.999, 0.999))

    target = rbar * np.outer(sd, sd)
    np.fill_diagonal(target, var)

    # pi = sum_ij mean_t ((x_i x_j) - S_ij)^2
    products = xc[:, :, None] * xc[:, None, :]
    pi_matrix = np.mean((products - sample[None, :, :]) ** 2, axis=0)
    pi = float(pi_matrix.sum())

    # rho for the constant-correlation target (Ledoit & Wolf 2003, eq. 6).
    rho = float(np.trace(pi_matrix))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            theta_ii_ij = np.mean((xc[:, i] ** 2 - sample[i, i]) * (xc[:, i] * xc[:, j] - sample[i, j]))
            theta_jj_ij = np.mean((xc[:, j] ** 2 - sample[j, j]) * (xc[:, i] * xc[:, j] - sample[i, j]))
            rho += (rbar / 2.0) * (
                np.sqrt(sample[j, j] / sample[i, i]) * theta_ii_ij
                + np.sqrt(sample[i, i] / sample[j, j]) * theta_jj_ij
            )

    gamma = float(np.sum((target - sample) ** 2))
    if gamma <= 1e-18:
        intensity = 0.0
    else:
        kappa = (pi - rho) / gamma
        intensity = float(np.clip(kappa / t, 0.0, 1.0))
    # Keep the estimate strictly inside (0, 1) for numerical stability and to
    # make the reported intensity interpretable (a pure sample covariance is
    # represented by a tiny but non-zero shrink).
    intensity = float(np.clip(intensity, 1e-6, 1.0 - 1e-6))

    shrunk = (1.0 - intensity) * sample + intensity * target
    if annualize:
        shrunk = shrunk * periods
    shrunk = (shrunk + shrunk.T) / 2.0
    return pd.DataFrame(shrunk, index=clean.columns, columns=clean.columns), intensity


def nearest_psd(cov: pd.DataFrame | np.ndarray, floor: float = 1e-10) -> pd.DataFrame:
    """Project a symmetric matrix onto the positive-semidefinite cone.

    Eigenvalues below ``floor`` are clipped and the matrix is reconstructed,
    which is the standard nearest-PSD correction in Frobenius norm up to the
    choice of floor.
    """
    if isinstance(cov, pd.DataFrame):
        labels = cov.index
        matrix = cov.to_numpy(dtype=float)
    else:
        labels = None
        matrix = np.asarray(cov, dtype=float)
    matrix = (matrix + matrix.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    scale = max(float(eigenvalues.max()), 1.0)
    clipped = np.clip(eigenvalues, floor * scale, None)
    fixed = (eigenvectors * clipped) @ eigenvectors.T
    fixed = (fixed + fixed.T) / 2.0
    if labels is None:
        return pd.DataFrame(fixed)
    return pd.DataFrame(fixed, index=labels, columns=labels)


def condition_number(cov: pd.DataFrame) -> float:
    """Ratio of largest to smallest eigenvalue (a conditioning diagnostic)."""
    eigenvalues = np.linalg.eigvalsh((cov.to_numpy() + cov.to_numpy().T) / 2.0)
    smallest = float(np.min(eigenvalues))
    if smallest <= 0:
        return float("inf")
    return float(np.max(eigenvalues) / smallest)
