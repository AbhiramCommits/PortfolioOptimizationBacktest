"""Central configuration for the PortfolioOptimizationBacktest project.

All tunable research parameters live here so that every module and entry point
consumes one frozen, documented source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Universe and benchmark definitions
# ---------------------------------------------------------------------------
# Twelve liquid, long-history US-listed ETFs spanning equity, rates, credit,
# commodities and real estate.  BIL is downloaded as the risk-free proxy but is
# excluded from the investable universe.
UNIVERSE: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",
    "TLT",
    "IEF",
    "LQD",
    "HYG",
    "GLD",
    "DBC",
    "VNQ",
)
BENCHMARKS: tuple[str, ...] = ("SPY",)

START: str = "2012-01-01"
END: str = "2024-12-31"
RISK_FREE_PROXY: str = "BIL"

TRADING_DAYS: int = 252
LOOKBACK_DAYS: int = 756  # ~3 years of daily observations
COST_BPS: float = 10.0  # one-way transaction cost, basis points
MAX_WEIGHT: float = 0.40
SEED: int = 7

# BIL is required to build the MKT/COMMOD factors and to compute excess
# returns, so it is part of the price download even though it is not investable.
PRICE_TICKERS: tuple[str, ...] = UNIVERSE + (RISK_FREE_PROXY,)

DATA_DIR = "data/raw"
PRICES_CSV = "data/raw/prices.csv"
COVERAGE_CSV = "results/data_coverage.csv"


@dataclass(frozen=True)
class Config:
    """Immutable run configuration.

    Parameters
    ----------
    universe:
        Investable ETF tickers used by every optimizer and factor model.
    benchmarks:
        Tickers used for the buy-and-hold benchmark.  The 60/40 benchmark is
        constructed in code from SPY and IEF.
    start, end:
        Requested sample window (inclusive).
    risk_free_proxy:
        Ticker whose daily return proxies the risk-free rate.
    trading_days:
        Annualisation factor for daily statistics.
    lookback_days:
        Number of trailing daily observations available to a rebalance.
    cost_bps:
        One-way cost in basis points charged on traded notional.
    max_weight:
        Per-asset long-only position cap.
    seed:
        Seed used by synthetic data generators and any stochastic routines.
    """

    universe: tuple[str, ...] = UNIVERSE
    benchmarks: tuple[str, ...] = BENCHMARKS
    start: str = START
    end: str = END
    risk_free_proxy: str = RISK_FREE_PROXY
    trading_days: int = TRADING_DAYS
    lookback_days: int = LOOKBACK_DAYS
    cost_bps: float = COST_BPS
    max_weight: float = MAX_WEIGHT
    seed: int = SEED

    @property
    def price_tickers(self) -> tuple[str, ...]:
        """All tickers required from the price provider."""
        return self.universe + (self.risk_free_proxy,)


CONFIG = Config()
