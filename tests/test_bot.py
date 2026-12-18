import numpy as np
import pandas as pd
import pytest

from tradingbot import indicators as ind
from tradingbot.backtest import run_backtest
from tradingbot.bot import TradingBot
from tradingbot.broker import SimBroker
from tradingbot.config import Config
from tradingbot.data import load_synthetic
from tradingbot.risk import daily_loss_breached, position_size
from tradingbot.strategies import STRATEGIES, get_strategy

SYMBOLS = ["AAA", "BBB", "CCC"]


@pytest.fixture(scope="module")
def data():
    return {s: load_synthetic(s, days=1200, end="2026-12-18") for s in SYMBOLS}


def test_sma_and_rsi_basics():
    s = pd.Series(np.arange(1, 11, dtype=float))
    assert ind.sma(s, 3).iloc[-1] == 9.0
    assert ind.rsi(s, 3).iloc[-1] == 100.0          # only gains
    assert ind.rsi(s[::-1].reset_index(drop=True), 3).iloc[-1] == 0.0  # only losses


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_no_lookahead(name, data):
    """Signals up to date t must not change when future bars are appended."""
    df = data["AAA"]
    strat = get_strategy(name)
    full = strat.signals(df)
    cut = 900
    partial = strat.signals(df.iloc[:cut])
    pd.testing.assert_series_equal(full.iloc[:cut], partial, check_names=False)
    assert set(full.unique()) <= {0, 1}


def test_position_size_respects_risk_and_cap():
    cfg = Config(risk_per_trade=0.01, max_position_pct=0.2, stop_atr_mult=2)
    # risk: 100k * 1% / (2*2) = 250 shares; cap: 20k / 50 = 400 shares
    assert position_size(100_000, 50, 2, cfg) == 250
    # cap binds: risk would allow 2500 shares, cap = 20k/50 = 400
    assert position_size(100_000, 50, 0.2, cfg) == 400
    assert position_size(100_000, 50, float("nan"), cfg) == 0
    assert daily_loss_breached(96_000, 100_000, cfg)
    assert not daily_loss_breached(99_000, 100_000, cfg)


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_backtest_accounting(name, data):
    cfg = Config(symbols=SYMBOLS, slippage_bps=0, commission_per_share=0)
    res = run_backtest(data, get_strategy(name), cfg, start="2023-01-01")
    assert res.equity.index[0] >= pd.Timestamp("2023-01-01")
    assert (res.equity > 0).all()
    # With no costs, final equity = initial cash + sum of closed-trade P&L.
    pnl = res.trades["pnl"].sum() if not res.trades.empty else 0
    assert res.equity.iloc[-1] == pytest.approx(cfg.initial_cash + pnl, rel=1e-9)
    if not res.trades.empty:
        assert (res.trades["exit_date"] >= res.trades["entry_date"]).all()


def test_costs_reduce_returns(data):
    strat = get_strategy("donchian_breakout")
    free = run_backtest(data, strat, Config(slippage_bps=0), start="2023-01-01")
    costly = run_backtest(data, strat, Config(slippage_bps=20, commission_per_share=0.01), start="2023-01-01")
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]


def test_live_bot_on_sim_broker(data, tmp_path):
    cfg = Config(symbols=SYMBOLS, max_positions=2)
    broker = SimBroker(data, start_index=600)
    bot = TradingBot(cfg, broker, get_strategy("donchian_breakout"), state_path=tmp_path / "state.json")
    for _ in range(300):
        bot.run_once()
        assert len(broker.positions) <= cfg.max_positions
        assert broker.cash >= 0
        broker.advance()
    kinds = {f[2] for f in broker.fills}
    assert "BUY" in kinds and kinds & {"SELL", "STOP"}
    assert (tmp_path / "state.json").exists()


def test_dry_run_places_no_orders(data, tmp_path):
    broker = SimBroker(data, start_index=900)
    bot = TradingBot(Config(symbols=SYMBOLS), broker, get_strategy("sma_crossover", fast=5, slow=20),
                     dry_run=True, state_path=tmp_path / "s.json")
    bot.run_once()
    assert broker.fills == [] and not (tmp_path / "s.json").exists()
