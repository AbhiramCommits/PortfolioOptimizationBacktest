"""Pure statistical helpers operating on pandas Series of returns.

All functions are side-effect free, accept daily simple returns by default and
annualise with ``periods`` (252 for daily data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualize_return(returns: pd.Series | np.ndarray, periods: int = 252) -> float:
    """Geometric annualised return from periodic simple returns."""
    r = np.asarray(pd.Series(returns).dropna(), dtype=float)
    if r.size == 0 or np.any(1.0 + r <= 0):
        return float("nan")
    growth = float(np.prod(1.0 + r))
    return growth ** (periods / r.size) - 1.0


def annualize_vol(returns: pd.Series | np.ndarray, periods: int = 252) -> float:
    """Annualised sample standard deviation of periodic returns."""
    r = np.asarray(pd.Series(returns).dropna(), dtype=float)
    if r.size < 2:
        return float("nan")
    return float(np.std(r, ddof=1) * np.sqrt(periods))


def sharpe(
    returns: pd.Series | np.ndarray, rf: float = 0.0, periods: int = 252
) -> float:
    """Annualised Sharpe ratio using an annual risk-free rate ``rf``."""
    vol = annualize_vol(returns, periods)
    if not np.isfinite(vol) or vol == 0:
        return float("nan")
    return float((annualize_return(returns, periods) - rf) / vol)


def sortino(
    returns: pd.Series | np.ndarray, rf: float = 0.0, periods: int = 252
) -> float:
    """Annualised Sortino ratio using downside deviation below zero."""
    r = np.asarray(pd.Series(returns).dropna(), dtype=float)
    if r.size == 0:
        return float("nan")
    downside = np.minimum(r, 0.0)
    dd = float(np.sqrt(np.mean(downside**2)) * np.sqrt(periods))
    if dd == 0 or not np.isfinite(dd):
        return float("nan")
    return float((annualize_return(r, periods) - rf) / dd)


def max_drawdown(returns: pd.Series | np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (negative, e.g. -0.35)."""
    r = np.asarray(pd.Series(returns).dropna(), dtype=float)
    if r.size == 0:
        return float("nan")
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(wealth)
    return float(np.min(wealth / peak - 1.0))


def calmar(returns: pd.Series | np.ndarray, periods: int = 252) -> float:
    """Annualised return divided by the absolute maximum drawdown."""
    mdd = max_drawdown(returns)
    if not np.isfinite(mdd) or mdd == 0:
        return float("nan")
    return float(annualize_return(returns, periods) / abs(mdd))


def turnover(previous: pd.Series, new: pd.Series) -> float:
    """One-way portfolio turnover: ``0.5 * sum(|w_new - w_old|)``.

    The engine converts this to cost as ``2 * turnover * cost_bps`` so that each
    side of every trade is charged, equivalent to ``sum(|dw|) * bps``.
    """
    idx = previous.index.union(new.index)
    diff = new.reindex(idx).fillna(0.0) - previous.reindex(idx).fillna(0.0)
    return float(0.5 * np.abs(diff).sum())


def rolling_beta(
    asset: pd.Series, benchmark: pd.Series, window: int = 252
) -> pd.Series:
    """Rolling OLS beta of ``asset`` on ``benchmark``."""
    joined = pd.concat([asset, benchmark], axis=1, join="inner").dropna()
    a, b = joined.iloc[:, 0], joined.iloc[:, 1]
    cov = a.rolling(window).cov(b)
    var = b.rolling(window).var()
    return (cov / var).rename("beta")


def newey_west_tstat(series: pd.Series | np.ndarray, lags: int = 5) -> float:
    """t-statistic for the mean with Newey-West (Bartlett) standard errors."""
    x = np.asarray(pd.Series(series).dropna(), dtype=float)
    n = x.size
    if n < 2:
        return float("nan")
    mean = x.mean()
    demeaned = x - mean
    gamma0 = float(np.dot(demeaned, demeaned) / n)
    var = gamma0
    max_lag = min(lags, n - 1)
    for lag in range(1, max_lag + 1):
        gamma = float(np.dot(demeaned[lag:], demeaned[:-lag]) / n)
        weight = 1.0 - lag / (max_lag + 1.0)
        var += 2.0 * weight * gamma
    if var <= 0:
        return float("nan")
    se = np.sqrt(var / n)
    return float(mean / se)


def monthly_returns(returns: pd.Series) -> pd.Series:
    """Compound daily returns to month-end returns."""
    return (1.0 + returns).resample("ME").prod() - 1.0


def hit_rate(returns: pd.Series) -> float:
    """Share of positive calendar months."""
    m = monthly_returns(returns)
    return float((m > 0).mean()) if len(m) else float("nan")
