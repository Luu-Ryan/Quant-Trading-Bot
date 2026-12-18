"""Broker adapters. The bot only talks to the small `Broker` interface, so you can
add other brokers (IBKR, Tradier, ...) by implementing these methods."""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class Account:
    equity: float
    cash: float
    buying_power: float
    last_equity: float  # equity at the previous close


@dataclass
class Clock:
    is_open: bool
    now: datetime
    next_open: datetime
    next_close: datetime


class Broker(ABC):
    @abstractmethod
    def get_account(self) -> Account: ...
    @abstractmethod
    def get_positions(self) -> dict[str, int]: ...
    @abstractmethod
    def get_daily_bars(self, symbol: str, lookback_days: int) -> pd.DataFrame:
        """Completed daily bars only -- never today's partial bar."""
    @abstractmethod
    def get_clock(self) -> Clock: ...
    @abstractmethod
    def has_open_order(self, symbol: str) -> bool: ...
    @abstractmethod
    def buy(self, symbol: str, qty: int, stop: float) -> None:
        """Market buy with an attached GTC stop-loss."""
    @abstractmethod
    def close(self, symbol: str) -> None:
        """Cancel the symbol's open orders (e.g. its stop) and sell the position."""


class AlpacaBroker(Broker):
    """Alpaca (https://alpaca.markets). Paper trading by default.

    Needs ALPACA_API_KEY and ALPACA_SECRET_KEY in the environment.
    """

    def __init__(self, paper: bool = True, feed: str | None = None):
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY (see .env.example)")
        self.paper = paper
        self.feed = feed or os.getenv("ALPACA_DATA_FEED", "iex")  # free plans: iex
        self.trading = TradingClient(key, secret, paper=paper)
        self.data = StockHistoricalDataClient(key, secret)

    def get_account(self):
        a = self.trading.get_account()
        return Account(float(a.equity), float(a.cash), float(a.buying_power), float(a.last_equity))

    def get_positions(self):
        return {p.symbol: int(float(p.qty)) for p in self.trading.get_all_positions()}

    def get_daily_bars(self, symbol, lookback_days):
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        req = StockBarsRequest(
            symbol_or_symbols=symbol, timeframe=TimeFrame.Day,
            start=datetime.now() - timedelta(days=lookback_days),
            adjustment=Adjustment.ALL, feed=DataFeed(self.feed),
        )
        df = self.data.get_stock_bars(req).df
        if df.empty:
            return df
        df = df.xs(symbol, level="symbol") if isinstance(df.index, pd.MultiIndex) else df
        from .data import _normalize
        df = _normalize(df)
        today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
        return df[df.index < today]

    def get_clock(self):
        c = self.trading.get_clock()
        return Clock(c.is_open, c.timestamp, c.next_open, c.next_close)

    def has_open_order(self, symbol):
        from alpaca.trading.enums import OrderSide, QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self.trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol]))
        return any(o.side == OrderSide.BUY for o in orders)

    def buy(self, symbol, qty, stop):
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest, StopLossRequest

        order = self.trading.submit_order(MarketOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
            order_class=OrderClass.OTO, stop_loss=StopLossRequest(stop_price=round(stop, 2)),
        ))
        log.info("Submitted BUY %s x%d (stop %.2f), order id %s", symbol, qty, stop, order.id)

    def close(self, symbol):
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        for o in self.trading.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])):
            self.trading.cancel_order_by_id(o.id)
        order = self.trading.close_position(symbol)
        log.info("Submitted SELL %s (close position), order id %s", symbol, order.id)


class SimBroker(Broker):
    """In-memory broker that replays historical data, for exercising the live bot
    offline. Market orders fill at the current day's open; stops are checked on
    each `advance()`."""

    def __init__(self, data: dict[str, pd.DataFrame], start_index: int, cash: float = 100_000.0):
        self.data = data
        self.dates = pd.DatetimeIndex(sorted(set().union(*(d.index for d in data.values()))))
        self.i = start_index
        self.cash = cash
        self.positions: dict[str, int] = {}
        self.stops: dict[str, float] = {}
        self.last_equity = cash
        self.fills: list[tuple] = []

    @property
    def today(self):
        return self.dates[self.i]

    def _price(self, symbol, field="close", offset=0):
        df = self.data[symbol]
        rows = df[df.index <= self.dates[self.i + offset]]
        return float(rows[field].iloc[-1])

    def get_account(self):
        equity = self.cash + sum(q * self._price(s, "open") for s, q in self.positions.items())
        return Account(equity, self.cash, self.cash, self.last_equity)

    def get_positions(self):
        return dict(self.positions)

    def get_daily_bars(self, symbol, lookback_days):
        df = self.data[symbol]
        return df[df.index < self.today]

    def get_clock(self):
        t = self.today.to_pydatetime()
        return Clock(True, t, t, t)

    def has_open_order(self, symbol):
        return False

    def buy(self, symbol, qty, stop):
        px = self._price(symbol, "open")
        self.cash -= qty * px
        self.positions[symbol] = self.positions.get(symbol, 0) + qty
        self.stops[symbol] = stop
        self.fills.append((self.today, symbol, "BUY", qty, px))

    def close(self, symbol):
        qty = self.positions.pop(symbol)
        self.stops.pop(symbol, None)
        px = self._price(symbol, "open")
        self.cash += qty * px
        self.fills.append((self.today, symbol, "SELL", qty, px))

    def advance(self):
        """Finish today (trigger stops), then move to the next session."""
        for sym in list(self.positions):
            df = self.data[sym]
            if self.today in df.index and df.loc[self.today, "low"] <= self.stops[sym]:
                px = min(df.loc[self.today, "open"], self.stops[sym])
                qty = self.positions.pop(sym)
                self.stops.pop(sym)
                self.cash += qty * px
                self.fills.append((self.today, sym, "STOP", qty, px))
        self.last_equity = self.cash + sum(q * self._price(s) for s, q in self.positions.items())
        self.i += 1
