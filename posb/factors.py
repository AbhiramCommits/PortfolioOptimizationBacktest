"""Daily factor model and systematic-versus-idiosyncratic risk decomposition.

Factors are long/short return spreads built from the same ETF panel:

======== ============================================ ==========================
Name     Definition                                   Interpretation
======== ============================================ ==========================
MKT      SPY - BIL                                    US equity excess return
SIZE     IWM - SPY                                    Small minus large cap
INTL     EFA - SPY                                    International minus US
DURATION TLT - IEF                                    Long minus intermediate UST
CREDIT   HYG - LQD                                    High yield minus IG credit
COMMOD   DBC - BIL                                    Commodity excess return
MOM      12-1 cross-sectional momentum                Long top third / short
                                                      bottom third of universe
======== ============================================ ==========================

MOM is rebalanced monthly: at each month end the trailing twelve-month return
skipping the most recent month is computed for every ETF, the top third is
bought and the bottom third sold, and those weights are applied only from the
next trading day onward.  No factor uses information from the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import rebalance_dates
from .config import CONFIG


def _momentum_factor(returns: pd.DataFrame, universe: tuple[str, ...]) -> pd.Series:
    """12-1 cross-sectional momentum, applied with a one-day implementation lag."""
    index = returns.index
    month_ends = rebalance_dates(index, "M")
    weights = pd.DataFrame(0.0, index=month_ends, columns=list(universe), dtype=float)
    first_valid: pd.Timestamp | None = None

    for date in month_ends:
        position = int(index.get_loc(date))
        # 252 trading days of history, skipping the most recent 21 (~1 month).
        if position < 273:
            continue
        trailing = returns.iloc[position - 252 : position - 21][list(universe)]
        score = (1.0 + trailing).prod() - 1.0
        ranked = score.sort_values()
        k = max(1, len(universe) // 3)
        shorts = ranked.index[:k]
        longs = ranked.index[-k:]
        weights.loc[date, longs] = 1.0 / k
        weights.loc[date, shorts] = -1.0 / k
        if first_valid is None:
            first_valid = date

    # ffill keeps a signal live for its month; shift(1) applies it only on the
    # following trading day, so the signal date's own return is never used.
    daily_weights = weights.reindex(index).ffill().shift(1).fillna(0.0)
    factor = (daily_weights * returns[list(universe)]).sum(axis=1)
    if first_valid is not None:
        factor.loc[:first_valid] = np.nan
    return factor.rename("MOM")


def build_factors(
    returns: pd.DataFrame, universe: tuple[str, ...] = CONFIG.universe
) -> pd.DataFrame:
    """Construct the seven daily factor return series.

    Returns a DataFrame indexed by trading date with columns
    ``MKT, SIZE, INTL, DURATION, CREDIT, COMMOD, MOM``.  The panel is truncated
    to the first date on which all factors (including momentum) exist.
    """
    required = {"SPY", "IWM", "EFA", "TLT", "IEF", "HYG", "LQD", "DBC", CONFIG.risk_free_proxy}
    missing = required - set(returns.columns)
    if missing:
        raise ValueError(f"missing factor inputs: {sorted(missing)}")
    rf = CONFIG.risk_free_proxy
    factors = pd.DataFrame(
        {
            "MKT": returns["SPY"] - returns[rf],
            "SIZE": returns["IWM"] - returns["SPY"],
            "INTL": returns["EFA"] - returns["SPY"],
            "DURATION": returns["TLT"] - returns["IEF"],
            "CREDIT": returns["HYG"] - returns["LQD"],
            "COMMOD": returns["DBC"] - returns[rf],
            "MOM": _momentum_factor(returns, universe),
        },
        index=returns.index,
    )
    return factors.dropna(how="any")


def _newey_west_cov(
    design: np.ndarray, residuals: np.ndarray, lags: int = 5
) -> np.ndarray:
    """Newey-West covariance of OLS coefficients."""
    n = design.shape[0]
    xtx_inv = np.linalg.pinv(design.T @ design)
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    max_lag = min(lags, n - 1)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    return xtx_inv @ meat @ xtx_inv


def factor_regression(
    portfolio_returns: pd.Series,
    factors: pd.DataFrame,
    lags: int = 5,
    periods: int = CONFIG.trading_days,
) -> dict[str, object]:
    """Regress a return series on the factors with Newey-West inference.

    Returns a dictionary containing the annualised alpha, betas, Newey-West
    t-statistics (alpha and betas), R-squared, the systematic and idiosyncratic
    variance components and their shares of total variance.
    """
    joined = pd.concat(
        [portfolio_returns.rename("portfolio"), factors], axis=1, join="inner"
    ).dropna()
    if len(joined) < len(factors.columns) + 10:
        raise ValueError("not enough overlapping observations for the regression")
    y = joined["portfolio"].to_numpy(dtype=float)
    f = joined[list(factors.columns)].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(y)), f])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ beta

    nw_cov = _newey_west_cov(design, residuals, lags=lags)
    standard_errors = np.sqrt(np.maximum(np.diag(nw_cov), 0.0))
    tstats = np.divide(
        beta, standard_errors, out=np.full_like(beta, np.nan), where=standard_errors > 0
    )

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    cov_f = np.cov(f, rowvar=False, ddof=0)
    cov_f = np.atleast_2d(cov_f)
    loadings = beta[1:]
    systematic_var = float(loadings @ cov_f @ loadings)
    idio_var = float(np.var(residuals, ddof=0))
    total_var = systematic_var + idio_var
    if total_var <= 0:  # pragma: no cover - degenerate constant series
        raise ValueError("portfolio variance is zero")

    return {
        "alpha_annual": float(beta[0] * periods),
        "alpha_tstat": float(tstats[0]),
        "betas": pd.Series(loadings, index=factors.columns, name="beta"),
        "tstats": pd.Series(tstats[1:], index=factors.columns, name="tstat"),
        "r2": r2,
        "systematic_var": systematic_var,
        "idio_var": idio_var,
        "total_var": total_var,
        "systematic_share": systematic_var / total_var,
        "idio_share": idio_var / total_var,
        "n_obs": int(len(y)),
    }


def rolling_betas(
    portfolio_returns: pd.Series,
    factors: pd.DataFrame,
    window: int = 252,
) -> pd.DataFrame:
    """Rolling multiple-regression betas, one column per factor."""
    joined = pd.concat(
        [portfolio_returns.rename("portfolio"), factors], axis=1, join="inner"
    ).dropna()
    y = joined["portfolio"].to_numpy(dtype=float)
    f = joined[list(factors.columns)].to_numpy(dtype=float)
    rows = []
    for end in range(window, len(joined) + 1):
        yy = y[end - window : end]
        ff = f[end - window : end]
        design = np.column_stack([np.ones(window), ff])
        beta, *_ = np.linalg.lstsq(design, yy, rcond=None)
        rows.append(beta[1:])
    return pd.DataFrame(rows, index=joined.index[window - 1 :], columns=factors.columns)


def asset_level_decomposition(
    returns: pd.DataFrame, factors: pd.DataFrame
) -> pd.DataFrame:
    """Systematic/idiosyncratic decomposition for each ETF in the panel."""
    rows = {}
    for ticker in returns.columns:
        try:
            result = factor_regression(returns[ticker], factors)
        except ValueError:
            continue
        row = {
            "alpha_annual": result["alpha_annual"],
            "alpha_tstat": result["alpha_tstat"],
            "r2": result["r2"],
            "systematic_var": result["systematic_var"],
            "idio_var": result["idio_var"],
            "systematic_share": result["systematic_share"],
            "idio_share": result["idio_share"],
            "n_obs": result["n_obs"],
        }
        row.update({f"beta_{k}": v for k, v in result["betas"].items()})
        row.update({f"tstat_{k}": v for k, v in result["tstats"].items()})
        rows[ticker] = row
    return pd.DataFrame(rows).T
