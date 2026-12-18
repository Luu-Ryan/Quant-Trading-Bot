"""Event-driven daily portfolio backtester.

Timeline for each trading day t:
  1. At the open: fill orders decided at the close of t-1 (exits first, then entries).
  2. During the day: stop-losses trigger if the low touches the stop
     (filled at the stop, or at the open if the stock gapped below it).
  3. At the close: mark positions to market, then compute signals for tomorrow.
This avoids look-ahead bias: decisions only ever use data that was already known.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import indicators as ind
from .config import Config
from .risk import daily_loss_breached, position_size, stop_price
from .strategies import Strategy

TRADING_DAYS = 252


@dataclass
class Position:
    qty: int
    entry_price: float
    entry_date: pd.Timestamp
    stop: float


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    benchmark: pd.Series
    metrics: dict = field(default_factory=dict)

    def summary(self) -> str:
        width = max(len(k) for k in self.metrics)
        return "\n".join(f"{k:<{width}}  {v}" for k, v in self.metrics.items())


def run_backtest(data: dict[str, pd.DataFrame], strategy: Strategy, cfg: Config,
                 start: str | pd.Timestamp | None = None) -> BacktestResult:
    """`data` may include history before `start`; it is used only to warm up indicators."""
    symbols = list(data)
    all_dates = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data.values()))))
    dates = all_dates[all_dates >= pd.Timestamp(start)] if start is not None else all_dates
    if len(dates) < 2:
        raise ValueError("Not enough data after the start date")

    # Precompute per-symbol signals and ATR, aligned to the master calendar.
    frames = {}
    for sym, df in data.items():
        f = df.copy()
        f["signal"] = strategy.signals(df)
        f["atr"] = ind.atr(df, cfg.atr_period)
        frames[sym] = f.reindex(all_dates).loc[dates[0]:]

    slip = cfg.slippage_bps / 10_000
    cash = cfg.initial_cash
    positions: dict[str, Position] = {}
    stopped_out: set[str] = set()   # wait for the signal to reset after a stop-out
    pending_entries: list[str] = []
    pending_exits: list[str] = []
    trades: list[dict] = []
    equity_curve = np.empty(len(dates))
    last_close = {s: np.nan for s in symbols}
    prev_equity = cfg.initial_cash

    def close_position(sym, price, date, reason):
        nonlocal cash
        p = positions.pop(sym)
        cash += p.qty * price - p.qty * cfg.commission_per_share
        trades.append({
            "symbol": sym, "entry_date": p.entry_date, "entry_price": p.entry_price,
            "exit_date": date, "exit_price": price, "qty": p.qty,
            "pnl": (price - p.entry_price) * p.qty - 2 * p.qty * cfg.commission_per_share,
            "return_pct": (price / p.entry_price - 1) * 100, "reason": reason,
        })

    for i, date in enumerate(dates):
        bars = {s: frames[s].loc[date] for s in symbols}

        # 1. Fill yesterday's decisions at today's open.
        for sym in pending_exits:
            if sym in positions and not np.isnan(bars[sym]["open"]):
                close_position(sym, bars[sym]["open"] * (1 - slip), date, "signal")
        sizing_equity = prev_equity
        for sym in pending_entries:
            bar = bars[sym]
            if sym in positions or len(positions) >= cfg.max_positions or np.isnan(bar["open"]):
                continue
            atr_prev = frames[sym]["atr"].iloc[i - 1] if i > 0 else np.nan
            fill = bar["open"] * (1 + slip)
            qty = position_size(sizing_equity, fill, atr_prev, cfg)
            qty = min(qty, int(cash // (fill + cfg.commission_per_share)))
            if qty <= 0:
                continue
            cash -= qty * fill + qty * cfg.commission_per_share
            positions[sym] = Position(qty, fill, date, stop_price(fill, atr_prev, cfg))
        pending_entries, pending_exits = [], []

        # 2. Intraday stop-losses.
        for sym in list(positions):
            bar = bars[sym]
            if not np.isnan(bar["low"]) and bar["low"] <= positions[sym].stop:
                fill = min(bar["open"], positions[sym].stop) * (1 - slip)
                close_position(sym, fill, date, "stop")
                stopped_out.add(sym)

        # 3. Mark to market.
        for sym in symbols:
            if not np.isnan(bars[sym]["close"]):
                last_close[sym] = bars[sym]["close"]
        equity = cash + sum(p.qty * last_close[s] for s, p in positions.items())
        equity_curve[i] = equity

        # 4. Decide tomorrow's orders from today's close.
        halt_entries = daily_loss_breached(equity, prev_equity, cfg)
        for sym in symbols:
            sig = bars[sym]["signal"]
            if np.isnan(sig):
                continue
            if sig == 0:
                stopped_out.discard(sym)
                if sym in positions:
                    pending_exits.append(sym)
            elif sig == 1 and sym not in positions and sym not in stopped_out and not halt_entries:
                pending_entries.append(sym)
        prev_equity = equity

    # Close anything still open at the final close so trade stats are complete.
    for sym in list(positions):
        close_position(sym, last_close[sym], dates[-1], "end")

    equity = pd.Series(equity_curve, index=dates, name="equity")
    trades_df = pd.DataFrame(trades)
    benchmark = _buy_and_hold(data, dates, cfg.initial_cash)
    result = BacktestResult(equity, trades_df, benchmark)
    result.metrics = compute_metrics(equity, trades_df, benchmark, data, dates, strategy)
    return result


def _buy_and_hold(data, dates, cash) -> pd.Series:
    """Equal-weight buy-and-hold of the same symbols, for comparison."""
    closes = pd.DataFrame({s: df["close"] for s, df in data.items()}).reindex(dates).ffill()
    rel = closes / closes.bfill().iloc[0]
    return (rel.mean(axis=1) * cash).rename("benchmark")


def _stats(equity: pd.Series) -> dict:
    rets = equity.pct_change().dropna()
    years = max(len(equity) / TRADING_DAYS, 1e-9)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1
    vol = rets.std() * np.sqrt(TRADING_DAYS)
    sharpe = rets.mean() / rets.std() * np.sqrt(TRADING_DAYS) if rets.std() > 0 else 0.0
    max_dd = (equity / equity.cummax() - 1).min()
    return {"total": total, "cagr": cagr, "vol": vol, "sharpe": sharpe, "max_dd": max_dd}


def compute_metrics(equity, trades, benchmark, data, dates, strategy) -> dict:
    s, b = _stats(equity), _stats(benchmark)
    n = len(trades)
    wins = trades[trades["pnl"] > 0] if n else trades
    losses = trades[trades["pnl"] <= 0] if n else trades
    gross_loss = -losses["pnl"].sum() if n else 0
    return {
        "Strategy": repr(strategy),
        "Period": f"{dates[0].date()} -> {dates[-1].date()} ({len(dates)} days)",
        "Final equity": f"${equity.iloc[-1]:,.2f}",
        "Total return": f"{s['total']:.2%}  (buy & hold: {b['total']:.2%})",
        "CAGR": f"{s['cagr']:.2%}  (buy & hold: {b['cagr']:.2%})",
        "Volatility (ann.)": f"{s['vol']:.2%}  (buy & hold: {b['vol']:.2%})",
        "Sharpe ratio": f"{s['sharpe']:.2f}  (buy & hold: {b['sharpe']:.2f})",
        "Max drawdown": f"{s['max_dd']:.2%}  (buy & hold: {b['max_dd']:.2%})",
        "Trades": n,
        "Win rate": f"{len(wins) / n:.1%}" if n else "n/a",
        "Avg trade return": f"{trades['return_pct'].mean():.2f}%" if n else "n/a",
        "Profit factor": f"{wins['pnl'].sum() / gross_loss:.2f}" if n and gross_loss > 0 else "n/a",
        "Stop-outs": int((trades["reason"] == "stop").sum()) if n else 0,
    }


def plot(result: BacktestResult, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(result.equity.index, result.equity, label="Strategy", color="#2563eb", lw=1.6)
    ax1.plot(result.benchmark.index, result.benchmark, label="Equal-weight buy & hold",
             color="#9ca3af", lw=1.2)
    ax1.set_ylabel("Equity")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.25)
    dd = result.equity / result.equity.cummax() - 1
    ax2.fill_between(dd.index, dd * 100, 0, color="#dc2626", alpha=0.35)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.25)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
