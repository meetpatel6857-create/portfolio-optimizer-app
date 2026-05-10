"""Benchmark data fetching."""

import pandas as pd
from utils.data_loader import fetch_price_history
from data.nifty200_tickers import BENCHMARKS


def fetch_benchmarks(selected: list, start: str, end: str) -> pd.DataFrame:
    """
    Fetch price series for selected benchmark names.
    selected: list of names from BENCHMARKS keys.
    Returns a DataFrame indexed by date with one column per benchmark.
    """
    series_list = []
    for name in selected:
        ticker = BENCHMARKS.get(name)
        if not ticker:
            continue
        s = fetch_price_history(ticker, start, end)
        if not s.empty:
            s.name = name
            series_list.append(s)
    if not series_list:
        return pd.DataFrame()
    df = pd.concat(series_list, axis=1)
    return df.ffill().dropna(how="all")