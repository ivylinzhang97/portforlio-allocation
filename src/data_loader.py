"""Fetches and caches weekly adjusted close prices from Yahoo Finance."""

from __future__ import annotations

import os
import pickle
import numpy as np
import pandas as pd
import yfinance as yf


TICKERS = ["NVDA", "AVGO", "AMD", "TSLA", "GS"]
CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "weekly_prices.pkl")


def fetch_weekly_prices(
    tickers: list[str] = TICKERS,
    period_years: int = 5,
    end_date: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Return a DataFrame of weekly adjusted close prices.

    Columns are ticker symbols; index is weekly period-end dates.
    """
    if use_cache and os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            cached = pickle.load(f)
        print(f"Loaded cached price data ({len(cached)} weeks, {cached.index[0].date()} – {cached.index[-1].date()})")
        return cached

    end = pd.Timestamp(end_date) if end_date else pd.Timestamp.today()
    start = end - pd.DateOffset(years=period_years)

    print(f"Downloading weekly price data for {tickers} from {start.date()} to {end.date()} …")
    raw = yf.download(tickers, start=start, end=end, interval="1wk", auto_adjust=True, progress=False)

    # yfinance returns MultiIndex columns when multiple tickers; handle both
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"][tickers].dropna(how="all")
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices.index = pd.to_datetime(prices.index)
    prices = prices.dropna()

    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(prices, f)
    print(f"Saved {len(prices)} weeks of data to cache.")
    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute weekly log returns from price DataFrame."""
    return np.log(prices / prices.shift(1)).dropna()


def annualise_stats(weekly_returns: pd.DataFrame) -> dict:
    """Return annualised mean return vector and covariance matrix (52 weeks/year)."""
    mu = weekly_returns.mean() * 52
    sigma = weekly_returns.cov() * 52
    return {"mu": mu, "sigma": sigma}
