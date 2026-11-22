"""Tests for the price cache, download fallbacks and return cleaning."""

from __future__ import annotations

import numpy as np
import pandas as pd
import posb.data as data
import pytest


def _fake_yfinance_frame(tickers: list[str], periods: int = 300) -> pd.DataFrame:
    index = pd.bdate_range("2020-01-01", periods=periods)
    columns = pd.MultiIndex.from_product([["Close", "Open"], tickers])
    values = np.linspace(100.0, 120.0, periods)
    frame = pd.DataFrame(
        np.column_stack([values, values] * len(tickers)),
        index=index,
        columns=columns,
    )
    return frame


def test_download_prices_uses_yfinance(monkeypatch) -> None:
    import yfinance as yf

    monkeypatch.setattr(
        yf, "download", lambda *args, **kwargs: _fake_yfinance_frame(["SPY", "QQQ"])
    )
    prices = data.download_prices(("SPY", "QQQ"), "2020-01-01", "2020-12-31")
    assert prices.shape == (300, 2)
    assert list(prices.columns) == ["SPY", "QQQ"]


def test_download_prices_falls_back_to_stooq(monkeypatch) -> None:
    import yfinance as yf
    from pandas_datareader import data as pdr

    def fail(*args, **kwargs):
        raise RuntimeError("no network")

    index = pd.bdate_range("2020-01-01", periods=300)
    close = pd.DataFrame({"Close": np.linspace(100.0, 110.0, 300)}, index=index)

    monkeypatch.setattr(yf, "download", fail)
    monkeypatch.setattr(pdr, "DataReader", lambda *args, **kwargs: close.copy())
    prices = data.download_prices(("SPY", "QQQ"), "2020-01-01", "2020-12-31")
    assert prices.shape == (300, 2)
    assert list(prices.columns) == ["SPY", "QQQ"]


def test_download_prices_raises_when_all_providers_fail(monkeypatch) -> None:
    import yfinance as yf
    from pandas_datareader import data as pdr

    def fail(*args, **kwargs):
        raise RuntimeError("down")

    monkeypatch.setattr(yf, "download", fail)
    monkeypatch.setattr(pdr, "DataReader", fail)
    with pytest.raises(RuntimeError, match="all price providers failed"):
        data.download_prices(("SPY",), "2020-01-01", "2020-12-31")


def test_drop_short_history() -> None:
    index = pd.bdate_range("2005-01-03", periods=3000)
    prices = pd.DataFrame({"LONG": 100.0, "SHORT": np.nan}, index=index)
    prices.loc[index[-100:], "SHORT"] = 50.0
    kept, report = data._drop_short_history(prices)
    assert list(kept.columns) == ["LONG"]
    short_row = report[report["ticker"] == "SHORT"].iloc[0]
    assert short_row["status"].startswith("dropped_short_history")
    assert short_row["rows"] == 100


def test_to_returns_forward_fills_two_days(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(data, "ROOT", tmp_path)
    index = pd.bdate_range("2021-01-01", periods=8)
    prices = pd.DataFrame(
        {"A": 100.0 + np.arange(8), "B": 50.0 + np.arange(8)}, index=index
    )
    prices.loc[index[3], "A"] = np.nan
    returns = data.to_returns(prices)
    assert not returns.isna().any().any()
    assert len(returns) == 7


def test_to_returns_drops_rows_with_long_gaps(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(data, "ROOT", tmp_path)
    index = pd.bdate_range("2021-01-01", periods=10)
    prices = pd.DataFrame(
        {"A": 100.0 + np.arange(10), "B": 50.0 + np.arange(10)}, index=index
    )
    prices.loc[index[4:8], "A"] = np.nan
    returns = data.to_returns(prices)
    assert not returns.isna().any().any()
    assert len(returns) < 9


def test_download_and_cache_writes_snapshot(monkeypatch, tmp_path) -> None:
    index = pd.bdate_range("2005-01-03", periods=3000)
    frame = pd.DataFrame(
        {"LONG": np.linspace(100, 200, 3000)}, index=index
    )
    frame["SHORT"] = np.nan
    frame.loc[index[-100:], "SHORT"] = 50.0
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "download_prices", lambda *a, **k: frame)
    prices = data.download_and_cache()
    assert "SHORT" not in prices.columns
    assert (tmp_path / "data/raw/prices.csv").exists()


def test_load_prices_prefers_cache(monkeypatch, tmp_path) -> None:
    cache = tmp_path / "data/raw/prices.csv"
    cache.parent.mkdir(parents=True)
    index = pd.bdate_range("2020-01-01", periods=5)
    pd.DataFrame({"SPY": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=index).to_csv(
        cache, index_label="date"
    )
    monkeypatch.setattr(data, "ROOT", tmp_path)
    prices = data.load_prices()
    assert prices.shape == (5, 1)
    assert prices.index.min() == index[0]


def test_load_prices_downloads_when_cache_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(data, "ROOT", tmp_path)
    fake = pd.DataFrame({"SPY": [1.0, 2.0]})
    monkeypatch.setattr(data, "download_and_cache", lambda: fake)
    assert data.load_prices().equals(fake)


def test_real_panel_has_ten_years_of_daily_data(real_returns: pd.DataFrame) -> None:
    assert real_returns.shape[0] > 2500
    assert real_returns.shape[1] == 13
    assert (real_returns.index.max() - real_returns.index.min()).days > 365 * 10
    assert not real_returns.isna().any().any()


def test_load_returns_wrapper(monkeypatch, tmp_path) -> None:
    index = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"SPY": np.arange(5) + 100.0}, index=index)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "load_prices", lambda: prices)
    returns = data.load_returns()
    assert len(returns) == 4
