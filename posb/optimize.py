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


def _cap_normalize(weights: np.ndarray, max_weight: float) -> np.ndarray:
    """Project onto the capped simplex by clipping and water-filling."""
    w = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    if w.sum() <= 0:
        return _start(len(w), max_weight)
    w = w / w.sum()
    for _ in range(100):
        w = np.minimum(w, max_weight)
        total = float(w.sum())
        if abs(total - 1.0) < 1e-12:
            break
        if total < 1.0:
            free = w < max_weight - 1e-12
            if not free.any():
                break
            w[free] += (1.0 - total) / free.sum()
        else:
            w = w / total
    return w


def _solve(
    objective,
    n: int,
    max_weight: float,
    constraints: tuple[dict, ...] = (),
    bounds: list[tuple[float | None, float | None]] | None = None,
    x0: np.ndarray | None = None,
    ftol: float = 1e-14,
) -> np.ndarray:
    if bounds is None:
        bounds = [(0.0, max_weight)] * n
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}, *constraints)
    unbounded = all(low is None and high is None for low, high in bounds)

    def feasible(x: np.ndarray) -> bool:
        if unbounded:
            return abs(float(x.sum()) - 1.0) < 1e-6 and np.isfinite(x).all()
        return (
            np.isfinite(x).all()
            and abs(float(x.sum()) - 1.0) < 1e-5
            and x.min() >= -1e-7
            and x.max() <= max_weight + 1e-7
        )

    rng = np.random.default_rng(CONFIG.seed)
    starts = [np.asarray(x0 if x0 is not None else _start(n, max_weight), dtype=float)]
    for _ in range(8):
        jitter = _start(n, max_weight) * (1.0 + 0.25 * rng.standard_normal(n))
        starts.append(_cap_normalize(jitter, max_weight) if not unbounded else jitter / jitter.sum())

    best: np.ndarray | None = None
    best_value = np.inf
    for start in starts:
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 3000, "ftol": ftol},
        )
        candidate = np.asarray(result.x, dtype=float)
        if feasible(candidate):
            value = float(objective(candidate))
            if np.isfinite(value) and value < best_value:
                best_value = value
                best = candidate
            if result.success:
                return candidate
    if best is not None:  # accept a feasible near-optimum from a failed line search
        return best
    raise RuntimeError("SLSQP failed to produce a feasible portfolio")  # pragma: no cover


def _to_weights(raw: np.ndarray, labels: pd.Index, max_weight: float) -> pd.Series:
    w = np.asarray(raw, dtype=float)
    w[np.abs(w) < 1e-10] = 0.0
    w = _cap_normalize(w, max_weight)
    if w.sum() <= 0:
        raise RuntimeError("optimiser returned an all-zero portfolio")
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

    # Scaling the covariance (which leaves the tangency weights unchanged)
    # keeps the SLSQP objective well conditioned.
    scale = float(np.mean(np.diag(matrix))) or 1.0
    scaled = matrix / scale

    def objective(w: np.ndarray) -> float:
        vol = np.sqrt(max(float(w @ scaled @ w), _EPS))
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
    # Scale to unit spectral radius so SLSQP's absolute stopping tolerance is
    # meaningful, and use a very tight ftol for the validation comparison.
    scale = 1.0 / max(float(np.linalg.eigvalsh(matrix).max()), 1e-12)
    scaled = matrix * scale

    def objective(w: np.ndarray) -> float:
        return float(w @ scaled @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return 2.0 * scaled @ w

    def fun(w: np.ndarray) -> float:
        return objective(w)

    fun.jac = gradient  # type: ignore[attr-defined]
    raw = _solve(
        fun,
        n,
        max_weight=1.0,
        bounds=[(None, None)] * n,
        x0=np.full(n, 1.0 / n),
        ftol=1e-18,
    )
    return pd.Series(raw, index=cov.index, name="weight")
