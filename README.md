# Stock Trading Bot

A modular Python bot for trading US stocks. It includes:

- **3 strategies**: SMA crossover (trend), RSI(2) mean reversion, Donchian breakout
- **Risk management**: ATR-based position sizing (risks 1% of equity per trade), a broker-side stop-loss on every entry, a cap on position size, a max number of open positions, and a daily loss limit
- **Backtester**: daily, multi-symbol, with slippage and commission. It has no look-ahead (signals use the close, fills happen at the next open) and compares results against buy and hold.
- **Live trading** through [Alpaca](https://alpaca.markets). Uses **paper trading by default**. Real money needs `--live` and a typed confirmation.

> ⚠️ **This is educational software, not financial advice.** Most strategies that look good in a backtest lose money live. Run it in paper mode for weeks before you consider real money, and never trade money you can't afford to lose.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # then add your Alpaca paper API keys
```

## 1. Backtest

```bash
python main.py backtest --symbols SPY QQQ AAPL MSFT --start 2015-01-01 --plot
python main.py backtest --strategy rsi_reversion --symbols SPY --start 2010-01-01 --trades
python main.py backtest --strategy sma_crossover --params '{"fast": 20, "slow": 100}'
python main.py backtest --source csv --csv-dir data/ --symbols XYZ     # your own data/XYZ.csv
python main.py backtest --source synthetic                             # offline, fake data
```

By default, data comes from Yahoo Finance via `yfinance`, with prices adjusted for splits and dividends.

## 2. Paper trade

```bash
python main.py run --dry-run     # print today's signals and the orders it WOULD place
python main.py run --once        # place today's orders in the paper account, then exit
python main.py run               # run continuously, one cycle each trading day ~5 min after the open
```

Each day the bot:
1. Downloads completed daily bars for each symbol and computes the strategy signal.
2. **Exits**: if a held symbol's signal turns off, it cancels that symbol's stop-loss order and sells.
3. **Enters**: if a symbol's signal is on and the symbol isn't held, it sizes the position so that hitting the stop (2×ATR below) loses about 1% of equity. It then sends a market buy with a GTC stop-loss attached.
4. Skips new entries if equity fell more than 3% since yesterday, or if max positions is reached.
5. After a stop-out, waits for the signal to reset before buying that symbol again.

Logs go to `bot.log`. Small state (held symbols, stop-outs) goes to `bot_state.json`.

To keep it running, use `tmux`/`screen`, a systemd service, or cron with `--once` on weekdays after the open (e.g. `40 9 * * 1-5` in America/New_York).

## Configuration

Defaults are in `tradingbot/config.py`: symbols, risk per trade, stop distance, max positions, daily loss limit, and slippage. Most can be overridden on the command line (`--risk 0.005 --max-positions 3`) or with `BOT_SYMBOLS` / `BOT_STRATEGY`.

## Add your own strategy

```python
# tradingbot/strategies.py
class MyStrategy(Strategy):
    name = "my_strategy"
    def __init__(self, n=20):
        self.n = n
        self.warmup = n
    def signals(self, df):          # df: open/high/low/close/volume, daily
        return (df["close"] > df["close"].rolling(self.n).mean()).astype(int)   # 1=long, 0=flat
```

Then add it to `STRATEGIES`. Signals must only use data up to each row. `tests/test_bot.py::test_no_lookahead` checks this automatically for every registered strategy.

## Project layout

```
main.py                    CLI (backtest / run / strategies)
tradingbot/config.py       settings
tradingbot/indicators.py   SMA, RSI, ATR, channels
tradingbot/strategies.py   strategies + registry
tradingbot/risk.py         position sizing, stops, loss limit
tradingbot/data.py         Yahoo / CSV / synthetic data
tradingbot/backtest.py     backtester, metrics, chart
tradingbot/broker.py       Alpaca adapter + offline SimBroker
tradingbot/bot.py          daily live-trading loop
tests/                     pytest suite (`python -m pytest`)
```

## Limitations

- Daily bars only. This is not a day-trading or high-frequency bot.
- Long-only US equities. No shorting, options, or crypto.
- Backtests ignore taxes, partial fills, borrow costs, and survivorship bias in your symbol list.
- If a buy doesn't fill before the next run, the bot treats the symbol as stopped out and waits for the signal to reset.
