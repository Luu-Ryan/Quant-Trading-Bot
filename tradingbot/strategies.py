"""Trading strategies.

A strategy turns a daily OHLCV DataFrame into a target-position Series:
1 = want to be long, 0 = want to be flat. The value at date t uses data through
the close of t only; the bot acts on it at the next session's open.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from . import indicators as ind


class Strategy(ABC):
    name: str = "base"
    warmup: int = 0  # bars needed before signals are meaningful

    @abstractmethod
    def signals(self, df: pd.DataFrame) -> pd.Series: ...

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in vars(self).items())
        return f"{type(self).__name__}({params})"


def _stateful(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """Build a 0/1 position series from separate entry and exit conditions."""
    pos = np.zeros(len(entry), dtype=int)
    held = 0
    e, x = entry.fillna(False).to_numpy(), exit_.fillna(False).to_numpy()
    for i in range(len(pos)):
        if held and x[i]:
            held = 0
        elif not held and e[i]:
            held = 1
        pos[i] = held
    return pd.Series(pos, index=entry.index)


class SMACrossover(Strategy):
    """Trend following: long while the fast moving average is above the slow one."""

    name = "sma_crossover"

    def __init__(self, fast: int = 50, slow: int = 200):
        if fast >= slow:
            raise ValueError("fast must be < slow")
        self.fast, self.slow = fast, slow
        self.warmup = slow

    def signals(self, df):
        f, s = ind.sma(df["close"], self.fast), ind.sma(df["close"], self.slow)
        return (f > s).astype(int).where(s.notna(), 0)


class RSIMeanReversion(Strategy):
    """Buy short-term dips in a long-term uptrend; sell on the bounce."""

    name = "rsi_reversion"

    def __init__(self, rsi_period: int = 2, entry_rsi: float = 10, exit_rsi: float = 70, trend: int = 200):
        self.rsi_period, self.entry_rsi, self.exit_rsi, self.trend = rsi_period, entry_rsi, exit_rsi, trend
        self.warmup = trend

    def signals(self, df):
        close = df["close"]
        r = ind.rsi(close, self.rsi_period)
        trend = ind.sma(close, self.trend)
        entry = (r < self.entry_rsi) & (close > trend)
        exit_ = (r > self.exit_rsi) | (close < trend)
        return _stateful(entry, exit_)


class DonchianBreakout(Strategy):
    """Buy a breakout to an N-day high; exit on a break of the M-day low."""

    name = "donchian_breakout"

    def __init__(self, entry_period: int = 55, exit_period: int = 20):
        self.entry_period, self.exit_period = entry_period, exit_period
        self.warmup = entry_period + 1

    def signals(self, df):
        # Compare today's close to the channel of the *previous* N days.
        upper = ind.rolling_high(df["high"], self.entry_period).shift(1)
        lower = ind.rolling_low(df["low"], self.exit_period).shift(1)
        return _stateful(df["close"] > upper, df["close"] < lower)


STRATEGIES: dict[str, type[Strategy]] = {
    cls.name: cls for cls in (SMACrossover, RSIMeanReversion, DonchianBreakout)
}


def get_strategy(name: str, **params) -> Strategy:
    try:
        return STRATEGIES[name](**params)
    except KeyError:
        raise ValueError(f"Unknown strategy {name!r}. Choose from: {', '.join(STRATEGIES)}") from None
