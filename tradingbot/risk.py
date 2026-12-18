"""Position sizing and risk limits."""
from __future__ import annotations

import math

from .config import Config


def position_size(equity: float, price: float, atr_value: float, cfg: Config) -> int:
    """Shares to buy so that hitting the ATR stop loses ~risk_per_trade of equity,
    capped at max_position_pct of equity."""
    if not (equity > 0 and price > 0 and atr_value > 0) or math.isnan(atr_value):
        return 0
    stop_distance = cfg.stop_atr_mult * atr_value
    by_risk = equity * cfg.risk_per_trade / stop_distance
    by_cap = equity * cfg.max_position_pct / price
    return max(0, int(min(by_risk, by_cap)))


def stop_price(entry_price: float, atr_value: float, cfg: Config) -> float:
    return round(entry_price - cfg.stop_atr_mult * atr_value, 2)


def daily_loss_breached(equity: float, start_of_day_equity: float, cfg: Config) -> bool:
    if start_of_day_equity <= 0:
        return False
    return (equity - start_of_day_equity) / start_of_day_equity <= -cfg.daily_loss_limit
