"""Long-only Markowitz optimisers solved with SciPy's SLSQP.

Every public optimiser returns a pandas Series of weights indexed by ticker.
Weights sum to one, are non-negative and respect ``MAX_WEIGHT``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import CONFIG
from .covariance import nearest_psd

_EPS = 1e-12


def _prepare(
    cov: pd.DataFrame, max_weight: float
) -> tuple[np.ndarray, pd.Index]:
    if not isinstance(cov, pd.DataFrame):
        raise TypeError("cov must be a labelled pandas DataFrame")
    matrix = nearest_psd(cov).to_numpy(dtype=float)
    n = matrix.shape[0]
    if n * max_weight < 1.0 - 1e-9:
        raise ValueError("max_weight is too small for a fully invested long-only portfolio")
    return matrix, cov.index


def _start(n: int, max_weight: float) -> np.ndarray:
    x0 = np.full(n, min(1.0 / n, max_weight))
    x0 = x0 / x0.sum()
    return x0


def _solve(
    objective,
    n: int,
    max_weight: float,
    constraints: tuple[dict, ...] = (),
    bounds: list[tuple[float | None, float | None]] | None = None,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    if bounds is None:
        bounds = [(0.0, max_weight)] * n
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)},) + constraints
    result = minimize(
        objective,
        _start(n, max_weight) if x0 is None else x0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 2000, "ftol": 1e-14},
    )
    if not result.success:
        # Retry from a deterministic perturbation; SLSQP occasionally stops on
        # a scaling-related line-search failure for near-singular covariances.
        rng = np.random.default_rng(CONFIG.seed)
        for _ in range(3):
            alt = _start(n, max_weight) * (1.0 + 0.05 * rng.standard_normal(n))
            alt = np.clip(alt, 0.0, max_weight)
            alt /= alt.sum()
            result = minimize(
                objective,
                alt,
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options={"maxiter": 3000, "ftol": 1e-14},
            )
            if result.success:
                break
    if not result.success:  # pragma: no cover - numerical safety net
        raise RuntimeError(f"SLSQP failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def _to_weights(raw: np.ndarray, labels: pd.Index, max_weight: float) -> pd.Series:
    w = np.asarray(raw, dtype=float)
    w[np.abs(w) < 1e-10] = 0.0
    w = np.clip(w, 0.0, max_weight)
    total = w.sum()
    if total <= 0:
        raise RuntimeError("optimiser returned an all-zero portfolio")
    w = w / total
    # Guard against a renormalisation that nudges a weight over the cap.
    if w.max() > max_weight + 1e-9:
        w = np.minimum(w, max_weight)
        w = w / w.sum()
    return pd.Series(w, index=labels, name="weight")


def min_variance(cov: pd.DataFrame, max_weight: float = CONFIG.max_weight) -> pd.Series:
    """Global minimum-variance portfolio (long only, capped, fully invested)."""
    matrix, labels = _prepare(cov, max_weight)
    n = matrix.shape[0]

    def objective(w: np.ndarray) -> float:
        return float(w @ matrix @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return 2.0 * matrix @ w

    def fun(w: np.ndarray) -> float:  # scipy wants a callable with jac support
        return objective(w)

    fun.jac = gradient  # type: ignore[attr-defined]
    raw = _solve(fun, n, max_weight)
    return _to_weights(raw, labels, max_weight)


def max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    rf: float = 0.0,
    max_weight: float = CONFIG.max_weight,
) -> pd.Series:
    """Tangency portfolio maximising annualised excess return per unit of vol."""
    matrix, labels = _prepare(cov, max_weight)
    expected = mu.reindex(labels).to_numpy(dtype=float)
    n = matrix.shape[0]

    def objective(w: np.ndarray) -> float:
        vol = np.sqrt(max(float(w @ matrix @ w), _EPS))
        return float(-(w @ expected - rf) / vol)

    raw = _solve(objective, n, max_weight)
    return _to_weights(raw, labels, max_weight)


def risk_parity(cov: pd.DataFrame, max_weight: float = CONFIG.max_weight) -> pd.Series:
    """Equal risk-contribution portfolio.

    Minimises the dispersion of marginal risk contributions
    ``w_i (Cov w)_i`` as a share of total portfolio variance.
    """
    matrix, labels = _prepare(cov, max_weight)
    n = matrix.shape[0]
    target = 1.0 / n

    def objective(w: np.ndarray) -> float:
        variance = float(w @ matrix @ w)
        rc = w * (matrix @ w) / max(variance, _EPS)
        return float(np.sum((rc - target) ** 2))

    raw = _solve(objective, n, max_weight)
    return _to_weights(raw, labels, max_weight)


def equal_weight(tickers: pd.Index | list[str] | tuple[str, ...]) -> pd.Series:
    """Naive 1/N portfolio."""
    idx = pd.Index(tickers)
    if len(idx) == 0:
        raise ValueError("tickers must be non-empty")
    return pd.Series(1.0 / len(idx), index=idx, name="weight")


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Each asset's share of total portfolio variance, summing to one."""
    labels = cov.index
    weights = w.reindex(labels).fillna(0.0).to_numpy(dtype=float)
    matrix = cov.to_numpy(dtype=float)
    variance = float(weights @ matrix @ weights)
    if variance <= 0:
        raise ValueError("portfolio variance must be positive")
    contrib = weights * (matrix @ weights) / variance
    return pd.Series(contrib, index=labels, name="risk_contribution")


def max_achievable_return(mu: pd.Series, max_weight: float = CONFIG.max_weight) -> float:
    """Highest expected return attainable under long-only weights and a cap."""
    values = np.sort(mu.dropna().to_numpy(dtype=float))[::-1]
    remaining = 1.0
    total = 0.0
    for value in values:
        if remaining <= 1e-12:
            break
        alloc = min(max_weight, remaining)
        total += alloc * value
        remaining -= alloc
    return float(total)


def min_achievable_return(mu: pd.Series, max_weight: float = CONFIG.max_weight) -> float:
    """Lowest expected return attainable under long-only weights and a cap."""
    values = np.sort(mu.dropna().to_numpy(dtype=float))
    remaining = 1.0
    total = 0.0
    for value in values:
        if remaining <= 1e-12:
            break
        alloc = min(max_weight, remaining)
        total += alloc * value
        remaining -= alloc
    return float(total)


def mean_variance_target(
    mu: pd.Series,
    cov: pd.DataFrame,
    target_return: float,
    max_weight: float = CONFIG.max_weight,
) -> pd.Series:
    """Minimum-variance portfolio achieving a target expected return."""
    matrix, labels = _prepare(cov, max_weight)
    expected = mu.reindex(labels).to_numpy(dtype=float)
    n = matrix.shape[0]
    lower = min_achievable_return(mu, max_weight)
    upper = max_achievable_return(mu, max_weight)
    target = float(np.clip(target_return, lower, upper))
    # Stay a hair inside the attainable interval for numerical feasibility.
    target = float(np.clip(target, lower + 1e-12, upper - 1e-12))

    def objective(w: np.ndarray) -> float:
        return float(w @ matrix @ w)

    constraints = (
        {
            "type": "eq",
            "fun": lambda w: float(w @ expected - target),
            "jac": lambda w: expected,
        },
    )
    raw = _solve(objective, n, max_weight, constraints=constraints)
    return _to_weights(raw, labels, max_weight)


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    n_points: int = 50,
    rf: float = 0.0,
    max_weight: float = CONFIG.max_weight,
) -> pd.DataFrame:
    """Trace the long-only efficient frontier between min-var and max-return."""
    labels = cov.index
    expected = mu.reindex(labels)
    base = min_variance(cov, max_weight=max_weight)
    lower = float(base @ expected)
    upper = max_achievable_return(expected, max_weight)
    upper = max(upper - 1e-10, lower)
    targets = np.linspace(lower, upper, n_points)
    rows = []
    for target in targets:
        weights = mean_variance_target(expected, cov, float(target), max_weight=max_weight)
        variance = float(weights @ cov.loc[labels, labels] @ weights)
        vol = float(np.sqrt(max(variance, 0.0)))
        rows.append(
            {
                "target_return": float(weights @ expected),
                "vol": vol,
                "sharpe": float((weights @ expected - rf) / vol) if vol > 0 else np.nan,
                **weights.to_dict(),
            }
        )
    return pd.DataFrame(rows)


def closed_form_min_variance(cov: pd.DataFrame) -> pd.Series:
    """Unconstrained closed form ``inv(Cov) 1 / (1' inv(Cov) 1)``."""
    matrix = cov.to_numpy(dtype=float)
    inverse = np.linalg.pinv((matrix + matrix.T) / 2.0)
    ones = np.ones(matrix.shape[0])
    weights = inverse @ ones / float(ones @ inverse @ ones)
    return pd.Series(weights, index=cov.index, name="weight")


def numeric_unconstrained_min_variance(cov: pd.DataFrame) -> pd.Series:
    """SLSQP solution of the unconstrained min-variance problem (test helper)."""
    matrix = cov.to_numpy(dtype=float)
    n = matrix.shape[0]

    def objective(w: np.ndarray) -> float:
        return float(w @ matrix @ w)

    raw = _solve(
        objective,
        n,
        max_weight=1.0,
        bounds=[(None, None)] * n,
        x0=np.full(n, 1.0 / n),
    )
    return pd.Series(raw, index=cov.index, name="weight")
