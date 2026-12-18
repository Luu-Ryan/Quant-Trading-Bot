#!/usr/bin/env python3
"""Command-line entry point.

  python main.py backtest --source yfinance --symbols SPY QQQ --start 2015-01-01 --plot
  python main.py run --dry-run           # show what the bot would do today (Alpaca paper)
  python main.py run                     # trade the Alpaca paper account, daily
  python main.py strategies              # list strategies
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import pandas as pd

from tradingbot import data as data_mod
from tradingbot.backtest import plot, run_backtest
from tradingbot.config import Config
from tradingbot.strategies import STRATEGIES, get_strategy


def load_dotenv(path=".env"):
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def setup_logging(logfile: str | None = None):
    handlers = [logging.StreamHandler(sys.stdout)]
    if logfile:
        handlers.append(logging.FileHandler(logfile))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")


def build(args) -> tuple[Config, object]:
    cfg = Config.from_env(symbols=[s.upper() for s in args.symbols] if args.symbols else None,
                          strategy=args.strategy, risk_per_trade=args.risk,
                          max_positions=args.max_positions)
    params = json.loads(args.params) if args.params else {}
    return cfg, get_strategy(cfg.strategy, **params)


def cmd_backtest(args):
    cfg, strategy = build(args)
    cfg.initial_cash = args.cash
    # Fetch extra history before --start so indicators are warmed up on day one.
    warm_start = (pd.Timestamp(args.start) - pd.Timedelta(days=int(strategy.warmup * 1.5) + 30)).date().isoformat()
    data = {}
    for sym in cfg.symbols:
        df = data_mod.load(args.source, sym, warm_start, args.end, args.csv_dir)
        if len(df) <= strategy.warmup:
            sys.exit(f"{sym}: only {len(df)} bars, strategy needs > {strategy.warmup}")
        data[sym] = df
    result = run_backtest(data, strategy, cfg, start=args.start)
    if args.source == "synthetic":
        print("NOTE: synthetic random-walk data -- this only tests the plumbing.\n")
    print(result.summary())
    if args.trades and not result.trades.empty:
        print("\n" + result.trades.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if args.plot:
        plot(result, args.plot)
        print(f"\nChart saved to {args.plot}")
    if args.save_trades:
        result.trades.to_csv(args.save_trades, index=False)
        print(f"Trades saved to {args.save_trades}")


def cmd_run(args):
    from tradingbot.bot import TradingBot
    from tradingbot.broker import AlpacaBroker

    setup_logging(args.log)
    cfg, strategy = build(args)
    if args.live:
        print("!!! LIVE TRADING: real money will be used. !!!")
        if input("Type LIVE to continue: ").strip() != "LIVE":
            sys.exit("Aborted.")
    broker = AlpacaBroker(paper=not args.live)
    logging.info("Strategy %r on %s | %s account%s", strategy, ",".join(cfg.symbols),
                 "LIVE" if args.live else "PAPER", " | DRY RUN" if args.dry_run else "")
    bot = TradingBot(cfg, broker, strategy, dry_run=args.dry_run)
    if args.once or args.dry_run:
        bot.run_once()
    else:
        bot.run_forever()


def main():
    load_dotenv()
    p = argparse.ArgumentParser(description="Stock trading bot")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--symbols", nargs="+", help="tickers (default: config / BOT_SYMBOLS)")
    common.add_argument("--strategy", choices=list(STRATEGIES), help="default: sma_crossover")
    common.add_argument("--params", help='strategy params as JSON, e.g. \'{"fast": 20, "slow": 100}\'')
    common.add_argument("--risk", type=float, help="fraction of equity risked per trade (default 0.01)")
    common.add_argument("--max-positions", type=int)

    b = sub.add_parser("backtest", parents=[common], help="simulate a strategy on historical data")
    b.add_argument("--source", default="yfinance", choices=["yfinance", "csv", "synthetic"])
    b.add_argument("--csv-dir", default="data", help="folder of SYMBOL.csv files for --source csv")
    b.add_argument("--start", default="2015-01-01")
    b.add_argument("--end")
    b.add_argument("--cash", type=float, default=100_000)
    b.add_argument("--plot", nargs="?", const="backtest.png", help="save an equity chart (PNG)")
    b.add_argument("--trades", action="store_true", help="print every trade")
    b.add_argument("--save-trades", help="write trades to a CSV file")
    b.set_defaults(func=cmd_backtest)

    r = sub.add_parser("run", parents=[common], help="trade through Alpaca (paper by default)")
    r.add_argument("--once", action="store_true", help="run one decision cycle and exit")
    r.add_argument("--dry-run", action="store_true", help="log decisions without placing orders")
    r.add_argument("--live", action="store_true", help="use the LIVE (real money) account")
    r.add_argument("--log", default="bot.log", help="log file")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("strategies", help="list available strategies")
    s.set_defaults(func=lambda a: [print(f"{n:<18} {c.__doc__}") for n, c in STRATEGIES.items()])

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
