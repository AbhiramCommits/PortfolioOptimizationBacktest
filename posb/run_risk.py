"""Factor exposures and risk decomposition for every strategy.

Usage: ``python -m posb.run_risk``.  Writes
``results/factor_loadings.csv``, ``results/risk_decomposition.csv`` and
``results/rolling_betas.csv``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CONFIG
from .data import load_returns
from .factors import (
    asset_level_decomposition,
    build_factors,
    factor_regression,
    rolling_betas,
)
from .run_backtests import run_all

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BENCHMARKS = ("spy_buy_hold", "sixty_forty")


def decompose_all(
    returns: pd.DataFrame,
    write: bool = True,
    cost_bps: float = CONFIG.cost_bps,
    seed: int | None = None,
    results: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run backtests, then regress every strategy on the daily factor model."""
    if results is None:
        results = run_all(returns, write=False, cost_bps=cost_bps, seed=seed)
    factors = build_factors(returns)

    loading_rows: dict[str, dict[str, float]] = {}
    decomposition_rows: dict[str, dict[str, object]] = {}
    rolling: dict[str, pd.DataFrame] = {}

    for name, result in results.items():
        regression = factor_regression(result.net_returns, factors)
        betas = regression["betas"]
        tstats = regression["tstats"]
        loading_rows[name] = {
            "alpha_annual": regression["alpha_annual"],
            "alpha_tstat": regression["alpha_tstat"],
            "r2": regression["r2"],
            "n_obs": regression["n_obs"],
            **{f"beta_{k}": float(v) for k, v in betas.items()},
            **{f"tstat_{k}": float(v) for k, v in tstats.items()},
        }
        decomposition_rows[name] = {
            "category": "strategy",
            "alpha_annual": regression["alpha_annual"],
            "alpha_tstat": regression["alpha_tstat"],
            "r2": regression["r2"],
            "systematic_var": regression["systematic_var"],
            "idio_var": regression["idio_var"],
            "total_var": regression["total_var"],
            "systematic_share": regression["systematic_share"],
            "idio_share": regression["idio_share"],
            "n_obs": regression["n_obs"],
        }
        rolling[name] = rolling_betas(result.net_returns, factors, window=252)

    assets = asset_level_decomposition(returns[list(CONFIG.universe)], factors)
    for ticker, row in assets.iterrows():
        decomposition_rows[ticker] = {
            "category": "asset",
            "alpha_annual": row["alpha_annual"],
            "alpha_tstat": row["alpha_tstat"],
            "r2": row["r2"],
            "systematic_var": row["systematic_var"],
            "idio_var": row["idio_var"],
            "total_var": row["systematic_var"] + row["idio_var"],
            "systematic_share": row["systematic_share"],
            "idio_share": row["idio_share"],
            "n_obs": row["n_obs"],
        }

    loadings = pd.DataFrame(loading_rows).T
    loadings.index.name = "strategy"
    decomposition = pd.DataFrame(decomposition_rows).T
    decomposition.index.name = "portfolio"
    decomposition["systematic_share"] = decomposition["systematic_share"].astype(float)
    decomposition["idio_share"] = decomposition["idio_share"].astype(float)

    shares = decomposition["systematic_share"] + decomposition["idio_share"]
    if not ((shares - 1.0).abs() < 1e-6).all():
        raise AssertionError("systematic + idiosyncratic shares do not sum to 1")

    rolling_frame = pd.concat(rolling, axis=1, names=["strategy", "factor"])
    rolling_frame.index.name = "date"

    if write:
        RESULTS.mkdir(parents=True, exist_ok=True)
        loadings.to_csv(RESULTS / "factor_loadings.csv")
        decomposition.to_csv(RESULTS / "risk_decomposition.csv")
        rolling_frame.to_csv(RESULTS / "rolling_betas.csv")
    return loadings, decomposition, rolling_frame


def main() -> None:
    """CLI entry point."""
    returns = load_returns()
    loadings, decomposition, _ = decompose_all(returns, write=True)
    strategies = [n for n in decomposition.index if decomposition.loc[n, "category"] == "strategy"]
    print("\nFactor-model results (daily OLS, Newey-West lags=5):\n")
    header = (
        f"{'strategy':18s} {'alpha':>8s} {'t(alpha)':>9s} {'R2':>6s} "
        f"{'sys%':>7s} {'idio%':>7s} {'alpha/MOM':>10s}"
    )
    print(header)
    print("-" * len(header))
    for name in strategies:
        row = decomposition.loc[name]
        mom_beta = loadings.loc[name, "beta_MOM"]
        print(
            f"{name:18s} {row['alpha_annual']:8.4f} {row['alpha_tstat']:9.2f} "
            f"{row['r2']:6.3f} {row['systematic_share'] * 100:6.2f}% "
            f"{row['idio_share'] * 100:6.2f}% {mom_beta:10.3f}"
        )
    checksum = (decomposition["systematic_share"] + decomposition["idio_share"] - 1.0).abs().max()
    print(f"\nMax |systematic + idiosyncratic - 1| = {checksum:.2e}")
    print(f"Wrote factor loadings, risk decomposition and rolling betas to {RESULTS}")


if __name__ == "__main__":
    main()
