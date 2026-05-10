"""
Data loading utilities. Uses yfinance for price data with Streamlit caching
to avoid re-downloading on every interaction.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
from datetime import datetime, timedelta


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history(ticker: str, start: str, end: str) -> pd.Series:
    """
    Fetch adjusted close prices for a single ticker between start and end.
    Returns a pandas Series indexed by date. Empty Series on failure.
    """
    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            progress=False,
            auto_adjust=True,
            threads=False,
        )
        if df.empty:
            return pd.Series(dtype=float, name=ticker)
        # auto_adjust=True puts adjusted price in 'Close'
        if isinstance(df.columns, pd.MultiIndex):
            close = df["Close"].iloc[:, 0]
        else:
            close = df["Close"]
        close.name = ticker
        return close.dropna()
    except Exception as e:
        st.warning(f"Failed to fetch {ticker}: {e}")
        return pd.Series(dtype=float, name=ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_multiple_tickers(
    tickers: tuple, start: str, end: str
) -> pd.DataFrame:
    """
    Fetch prices for multiple tickers using a SINGLE date window.
    Returns a DataFrame with dates as index, tickers as columns.
    """
    if not tickers:
        return pd.DataFrame()
    series_list = []
    for t in tickers:
        s = fetch_price_history(t, start, end)
        if not s.empty:
            series_list.append(s)
    if not series_list:
        return pd.DataFrame()
    df = pd.concat(series_list, axis=1)
    return df.ffill().dropna(how="all")


def fetch_with_individual_dates(
    holdings: dict, end_date: str
) -> pd.DataFrame:
    """
    Each holding has its own start date.
    holdings: { ticker: {"start": date_str, "amount": float} }
    Returns DataFrame aligned on the union of dates, with NaN before
    each stock's purchase date.
    """
    series_list = []
    for ticker, info in holdings.items():
        s = fetch_price_history(ticker, info["start"], end_date)
        if not s.empty:
            series_list.append(s)
    if not series_list:
        return pd.DataFrame()
    df = pd.concat(series_list, axis=1)
    return df


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns."""
    return prices.pct_change().dropna(how="all")


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns. More appropriate for some metric calculations."""
    return np.log(prices / prices.shift(1)).dropna(how="all")