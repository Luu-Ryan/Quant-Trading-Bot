from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    symbols: list[str] = field(default_factory=lambda: ["SPY", "QQQ", "AAPL", "MSFT", "NVDA"])
    strategy: str = "sma_crossover"

    # --- Risk management ---
    risk_per_trade: float = 0.01      # fraction of equity lost if the stop is hit
    max_position_pct: float = 0.20    # max fraction of equity in any single position
    max_positions: int = 5            # max concurrent open positions
    atr_period: int = 14
    stop_atr_mult: float = 2.0        # stop-loss distance = stop_atr_mult * ATR
    daily_loss_limit: float = 0.03    # no new entries after equity falls this much in a day

    # --- Backtest costs ---
    initial_cash: float = 100_000.0
    commission_per_share: float = 0.0
    slippage_bps: float = 5.0         # 5 bps = 0.05% worse fill on every trade

    # --- Live ---
    lookback_days: int = 400          # calendar days of history fetched for signals
    state_file: str = "bot_state.json"

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        cfg = cls()
        if os.getenv("BOT_SYMBOLS"):
            cfg.symbols = [s.strip().upper() for s in os.environ["BOT_SYMBOLS"].split(",") if s.strip()]
        if os.getenv("BOT_STRATEGY"):
            cfg.strategy = os.environ["BOT_STRATEGY"]
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg
