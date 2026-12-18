"""Market data loaders. All return a DataFrame indexed by date with columns
open, high, low, close, volume (split/dividend adjusted where the source supports it)."""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.lower)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Data is missing columns: {sorted(missing)}")
    df = df[COLUMNS].astype(float)
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna()


def load_yfinance(symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(symbol).history(start=start, end=end, interval="1d", auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned from Yahoo Finance for {symbol}")
    return _normalize(df)


def load_csv(path: str | Path) -> pd.DataFrame:
    """CSV with a date column (first column or named 'date') plus OHLCV columns."""
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in ("date", "datetime", "timestamp")), df.columns[0])
    df = df.set_index(pd.to_datetime(df.pop(date_col)))
    return _normalize(df)


def load_synthetic(symbol: str, days: int = 2000, end: str | None = None, seed: int | None = None) -> pd.DataFrame:
    """Random-walk prices with drifting trend/volatility regimes. Useful for offline
    testing of the plumbing -- results say nothing about real markets."""
    if seed is None:
        seed = zlib.crc32(symbol.encode())
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp(end or pd.Timestamp.today()).normalize(), periods=days)

    regime_len = rng.integers(60, 250, size=days // 60 + 2)
    drift = np.repeat(rng.normal(0.0004, 0.0012, size=len(regime_len)), regime_len)[:days]
    vol = np.repeat(rng.uniform(0.008, 0.025, size=len(regime_len)), regime_len)[:days]
    rets = rng.normal(drift, vol)
    close = 100 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0, vol * 0.3))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol * 0.5)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol * 0.5)))
    volume = rng.integers(1_000_000, 10_000_000, size=days)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )


def load(source: str, symbol: str, start: str | None = None, end: str | None = None,
         csv_dir: str | None = None) -> pd.DataFrame:
    if source == "yfinance":
        return load_yfinance(symbol, start, end)
    if source == "csv":
        df = load_csv(Path(csv_dir or "data") / f"{symbol}.csv")
    elif source == "synthetic":
        df = load_synthetic(symbol, end=end)
    else:
        raise ValueError(f"Unknown data source {source!r} (use yfinance, csv, or synthetic)")
    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index <= pd.Timestamp(end)]
    return df
