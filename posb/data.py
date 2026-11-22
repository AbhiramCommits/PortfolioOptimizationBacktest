"""Market-data layer: download, cache, clean and convert ETF prices.

The snapshot written to ``data/raw/prices.csv`` is committed to the repository
so that every downstream result is reproducible without network access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG, COVERAGE_CSV, PRICES_CSV, START, END

ROOT = Path(__file__).resolve().parents[1]


def _path(relative: str) -> Path:
    p = ROOT / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _flatten_yfinance(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise the MultiIndex frame returned by yfinance to ticker columns."""
    if raw is None or len(raw) == 0:
        raise ValueError("yfinance returned no data")
    if isinstance(raw.columns, pd.MultiIndex):
        # Newer yfinance: (field, ticker); older: (ticker, field).
        fields = set(raw.columns.get_level_values(0))
        if "Close" in fields:
            out = raw["Close"]
        elif "Close" in set(raw.columns.get_level_values(1)):
            out = raw.xs("Close", axis=1, level=1)
        else:  # pragma: no cover - defensive
            raise ValueError(f"no Close field in columns: {raw.columns}")
    else:
        out = raw[["Close"]].copy()
        if out.shape[1] == 1 and not isinstance(raw.columns, pd.Index):
            out.columns = [str(raw.columns[0])]
    out = out.sort_index()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out.astype(float)


def download_prices(
    tickers: tuple[str, ...] | list[str],
    start: str = START,
    end: str = END,
) -> pd.DataFrame:
    """Download adjusted daily closes, falling back to Stooq on failure.

    Parameters
    ----------
    tickers:
        Tickers to request.
    start, end:
        Inclusive calendar bounds.

    Returns
    -------
    pandas.DataFrame
        Adjusted closes indexed by trading date with one column per ticker.
    """
    tickers = list(dict.fromkeys(tickers))
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    errors: list[str] = []

    try:
        import yfinance as yf

        raw = yf.download(
            tickers,
            start=start,
            end=end_exclusive,
            auto_adjust=True,
            progress=False,
            group_by="column",
            threads=True,
        )
        prices = _flatten_yfinance(raw)
        prices = prices.reindex(columns=tickers)
        if prices.dropna(how="all").empty:
            raise ValueError("empty adjusted-close frame")
        # Keep a download that covers at least one ticker.
        if prices.shape[0] < 100:
            raise ValueError(f"only {prices.shape[0]} rows returned")
        prices = prices.dropna(how="all")
        if prices.notna().sum().max() < 100:
            raise ValueError("no ticker has 100 observations")
        return prices
    except Exception as exc:  # network / provider failure
        errors.append(f"yfinance: {exc}")

    try:  # pragma: no cover - exercised only when yfinance is unavailable
        from pandas_datareader import data as pdr

        frames = {}
        for ticker in tickers:
            frame = pdr.DataReader(ticker, "stooq", start=start, end=end)
            frames[ticker] = frame["Close"]
        prices = pd.DataFrame(frames).sort_index()
        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        if prices.dropna(how="all").empty:
            raise ValueError("stooq returned no data")
        return prices.astype(float)
    except Exception as exc:
        errors.append(f"stooq: {exc}")

    raise RuntimeError("all price providers failed: " + " | ".join(errors))


def _drop_short_history(
    prices: pd.DataFrame, min_years: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop tickers with less than ``min_years`` of observed price history."""
    rows = []
    keep: list[str] = []
    for ticker in prices.columns:
        valid = prices[ticker].dropna()
        first = valid.index.min() if len(valid) else pd.NaT
        last = valid.index.max() if len(valid) else pd.NaT
        span_days = (last - first).days if len(valid) else 0
        status = "kept"
        if len(valid) == 0 or span_days < min_years * 365.25:
            status = f"dropped_short_history(<{min_years}y)"
        else:
            keep.append(ticker)
        rows.append(
            {
                "ticker": ticker,
                "first_date": first.date() if pd.notna(first) else "",
                "last_date": last.date() if pd.notna(last) else "",
                "rows": int(valid.shape[0]),
                "nan_count": int(prices[ticker].isna().sum()),
                "status": status,
            }
        )
    return prices[keep].copy(), pd.DataFrame(rows)


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert prices to aligned daily simple returns.

    Prices are forward-filled for at most two days, then any date on which an
    asset is still missing is removed so that every covariance estimate sees a
    rectangular panel.  A coverage report is written to
    ``results/data_coverage.csv``.
    """
    prices = prices.sort_index()
    filled = prices.ffill(limit=2)
    returns = filled.pct_change(fill_method=None)
    returns = returns.iloc[1:]
    returns = returns.replace([np.inf, -np.inf], np.nan)
    returns = returns.dropna(how="any")

    coverage_rows = []
    for ticker in prices.columns:
        valid = prices[ticker].dropna()
        coverage_rows.append(
            {
                "ticker": ticker,
                "first_date": valid.index.min().date() if len(valid) else "",
                "last_date": valid.index.max().date() if len(valid) else "",
                "rows": int(valid.shape[0]),
                "nan_count": int(prices[ticker].isna().sum()),
                "status": "kept",
            }
        )
    panel_row = {
        "ticker": "PANEL",
        "first_date": returns.index.min().date(),
        "last_date": returns.index.max().date(),
        "rows": int(returns.shape[0]),
        "nan_count": int(returns.isna().sum().sum()),
        "status": "ok",
    }
    coverage = pd.DataFrame([panel_row] + coverage_rows)
    out = _path(COVERAGE_CSV)
    coverage.to_csv(out, index=False)
    print(
        f"Coverage: {returns.shape[0]} rows x {returns.shape[1]} assets, "
        f"{returns.index.min().date()} -> {returns.index.max().date()}; "
        f"report -> {COVERAGE_CSV}"
    )
    return returns


def download_and_cache() -> pd.DataFrame:
    """Download the configured panel and commit-ready the raw snapshot."""
    prices = download_prices(CONFIG.price_tickers, START, END)
    prices, report = _drop_short_history(prices)
    dropped = report.loc[report["status"] != "kept", "ticker"].tolist()
    if dropped:
        print(f"Dropped tickers with <10 years of history: {dropped}")
    # Re-index to business days covered by data, preserving provider holidays by
    # leaving the union of observed dates only.
    prices = prices.dropna(how="all")
    out = _path(PRICES_CSV)
    prices.to_csv(out, index_label="date")
    print(f"Wrote price snapshot {prices.shape} -> {PRICES_CSV}")
    return prices


def load_prices() -> pd.DataFrame:
    """Load the committed snapshot, downloading and caching it if absent."""
    path = _path(PRICES_CSV)
    if path.exists():
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
        prices.index.name = "date"
        return prices.sort_index()
    return download_and_cache()


def load_returns() -> pd.DataFrame:
    """Convenience wrapper returning the cleaned daily return panel."""
    return to_returns(load_prices())


if __name__ == "__main__":  # pragma: no cover - operational entry point
    frame = download_and_cache()
    print(frame.shape, frame.index.min(), frame.index.max())
