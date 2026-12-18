"""The live trading loop.

Runs once per trading day shortly after the open: it reads completed daily bars,
computes each symbol's signal, closes positions whose signal turned off, and opens
new positions (with a broker-side stop-loss) for symbols whose signal is on.
This mirrors the backtester exactly (signal at close t, act at open t+1).
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import indicators as ind
from .broker import Broker
from .config import Config
from .risk import daily_loss_breached, position_size, stop_price
from .strategies import Strategy

log = logging.getLogger(__name__)


class TradingBot:
    def __init__(self, cfg: Config, broker: Broker, strategy: Strategy, dry_run: bool = False,
                 state_path: str | None = None):
        self.cfg, self.broker, self.strategy, self.dry_run = cfg, broker, strategy, dry_run
        self.state_path = Path(state_path or cfg.state_file)
        self.state = self._load_state()

    # --- persistence -----------------------------------------------------
    def _load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {"held": [], "stopped_out": [], "last_run": None}

    def _save_state(self) -> None:
        if not self.dry_run:
            self.state_path.write_text(json.dumps(self.state, indent=2))

    # --- one decision cycle ----------------------------------------------
    def run_once(self) -> dict:
        account = self.broker.get_account()
        positions = self.broker.get_positions()
        log.info("Equity $%.2f | cash $%.2f | positions %s", account.equity, account.cash, positions or "none")

        # Anything we held last run that's gone now (and we didn't sell) was stopped out.
        stopped = set(self.state["stopped_out"])
        for sym in self.state["held"]:
            if sym not in positions:
                log.info("%s no longer held -- assuming stop-loss filled", sym)
                stopped.add(sym)

        halt = daily_loss_breached(account.equity, account.last_equity, self.cfg)
        if halt:
            log.warning("Daily loss limit hit (%.1f%%): no new entries today", self.cfg.daily_loss_limit * 100)

        exits, entries = [], []
        for sym in self.cfg.symbols:
            try:
                df = self.broker.get_daily_bars(sym, self.cfg.lookback_days)
            except Exception as e:  # keep going if one symbol's data fails
                log.error("Could not fetch bars for %s: %s", sym, e)
                continue
            if len(df) <= self.strategy.warmup:
                log.warning("%s: only %d bars, need > %d -- skipping", sym, len(df), self.strategy.warmup)
                continue
            signal = int(self.strategy.signals(df).iloc[-1])
            atr_now = float(ind.atr(df, self.cfg.atr_period).iloc[-1])
            last_close = float(df["close"].iloc[-1])
            log.info("%-5s close %.2f  ATR %.2f  signal %d", sym, last_close, atr_now, signal)

            if signal == 0:
                stopped.discard(sym)
                if sym in positions:
                    exits.append(sym)
            elif sym not in positions and sym not in stopped and not halt:
                entries.append((sym, last_close, atr_now))

        for sym in exits:
            log.info("EXIT %s", sym)
            if not self.dry_run:
                self.broker.close(sym)
            positions.pop(sym, None)

        cash = account.cash
        for sym, price, atr_now in entries:
            if len(positions) >= self.cfg.max_positions:
                log.info("Max positions (%d) reached; skipping %s", self.cfg.max_positions, sym)
                break
            if self.broker.has_open_order(sym):
                log.info("%s already has an open buy order; skipping", sym)
                continue
            qty = position_size(account.equity, price, atr_now, self.cfg)
            qty = min(qty, int(cash * 0.98 // price))  # small buffer for the open gapping up
            if qty <= 0:
                log.info("%s: position size is 0; skipping", sym)
                continue
            stop = stop_price(price, atr_now, self.cfg)
            log.info("ENTER %s x%d (~$%.0f), stop %.2f", sym, qty, qty * price, stop)
            if not self.dry_run:
                self.broker.buy(sym, qty, stop)
            positions[sym] = qty
            cash -= qty * price

        self.state.update(held=sorted(positions), stopped_out=sorted(stopped),
                          last_run=datetime.now(timezone.utc).date().isoformat())
        self._save_state()
        return {"exits": exits, "entries": [e[0] for e in entries if e[0] in positions]}

    # --- scheduler -------------------------------------------------------
    def run_forever(self, minutes_after_open: int = 5) -> None:
        log.info("Bot started (%s). Ctrl+C to stop.", "DRY RUN" if self.dry_run else "orders enabled")
        while True:
            try:
                clock = self.broker.get_clock()
                today = clock.now.astimezone(timezone.utc).date().isoformat()
                if clock.is_open and self.state.get("last_run") != today:
                    self.run_once()  # records last_run = today
                    continue
                target = clock.next_open + timedelta(minutes=minutes_after_open)
                wait = max(60.0, (target - clock.now).total_seconds())
                log.info("Next run around %s (sleeping %.1f h)", target, wait / 3600)
                time.sleep(min(wait, 6 * 3600))
            except KeyboardInterrupt:
                log.info("Stopped.")
                return
            except Exception:
                log.exception("Error in main loop; retrying in 5 minutes")
                time.sleep(300)
