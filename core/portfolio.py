"""
Sauron — Portfolio Tracker
core/portfolio.py

Source of truth for positions, equity, and PnL. All mutations go through
this module. Never modified by Claude — only by execution.py after risk
approval.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger("sauron.portfolio")


@dataclass
class Position:
    symbol: str
    side: str                   # "long" or "short"
    size_usd: float             # margin committed (actual capital at risk)
    entry_price: float
    stop_price: Optional[float] = None
    target_price: Optional[float] = None     # take-profit level
    leverage: float = 1.0                    # 1.0 = no leverage
    opened_at: float = field(default_factory=time.time)
    peak_price: Optional[float] = None       # best price seen (for trailing stop)
    initial_stop_dist_pct: Optional[float] = None  # original stop distance %, set once

    @property
    def notional_usd(self) -> float:
        """Total market exposure = margin * leverage."""
        return self.size_usd * self.leverage

    def unrealized_pnl_pct(self, current_price: float) -> float:
        """PnL as % of margin, accounting for leverage."""
        if self.entry_price == 0:
            return 0.0
        if self.side == "long":
            price_pct = (current_price - self.entry_price) / self.entry_price * 100
        else:
            price_pct = (self.entry_price - current_price) / self.entry_price * 100
        return price_pct * self.leverage

    def unrealized_pnl_usd(self, current_price: float) -> float:
        """PnL in dollars, accounting for leverage."""
        return self.size_usd * self.unrealized_pnl_pct(current_price) / 100

    def hold_duration_hours(self) -> float:
        return (time.time() - self.opened_at) / 3600

    def to_dict(self, current_price: float) -> dict:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "size_usd": self.size_usd,
            "notional_usd": round(self.notional_usd, 2),
            "leverage": self.leverage,
            "entry_price": self.entry_price,
            "current_price": current_price,
            "unrealized_pnl_pct": round(self.unrealized_pnl_pct(current_price), 2),
            "unrealized_pnl_usd": round(self.unrealized_pnl_usd(current_price), 2),
            "hold_duration_hours": round(self.hold_duration_hours(), 1),
            "stop_price": self.stop_price,
        }


@dataclass
class TradeRecord:
    symbol: str
    side: str
    result: str     # "win", "loss", "breakeven"
    pnl_pct: float
    hold_hours: float
    closed_at: str


class Portfolio:
    """
    Tracks equity, positions, and trade history.

    Usage:
        port = Portfolio(starting_equity=10000)
        port.open_position("BTC/USDT", "long", 2000, 85000, stop=83000)
        snap = port.snapshot(prices)
    """

    def __init__(self, starting_equity: float = 10_000.0):
        self.starting_equity = starting_equity
        self.cash = starting_equity
        self.positions: dict[str, Position] = {}   # symbol → Position
        self.trade_history: list[TradeRecord] = []
        self.daily_start_equity: float = starting_equity
        self._last_daily_reset: str = ""

    def open_position(
        self,
        symbol: str,
        side: str,
        size_usd: float,
        entry_price: float,
        stop_price: Optional[float] = None,
        leverage: float = 1.0,
    ) -> bool:
        if symbol in self.positions:
            logger.warning("Position already open for %s — skipping", symbol)
            return False
        if size_usd > self.cash:
            logger.warning("Insufficient cash: need $%.2f, have $%.2f", size_usd, self.cash)
            return False

        self.cash -= size_usd
        self.positions[symbol] = Position(
            symbol=symbol, side=side, size_usd=size_usd,
            entry_price=entry_price, stop_price=stop_price,
            leverage=leverage,
        )
        notional = size_usd * leverage
        logger.info("Opened %s %s margin=$%.0f notional=$%.0f (%.0fx) @ $%.2f (stop: %s)",
                     side.upper(), symbol, size_usd, notional, leverage, entry_price,
                     f"${stop_price:.2f}" if stop_price else "none")
        return True

    def close_position(self, symbol: str, exit_price: float) -> Optional[TradeRecord]:
        pos = self.positions.pop(symbol, None)
        if not pos:
            logger.warning("No position to close for %s", symbol)
            return None

        pnl_pct = pos.unrealized_pnl_pct(exit_price)
        pnl_usd = pos.size_usd * pnl_pct / 100
        self.cash += pos.size_usd + pnl_usd

        if pnl_pct > 0.1:
            result = "win"
        elif pnl_pct < -0.1:
            result = "loss"
        else:
            result = "breakeven"

        record = TradeRecord(
            symbol=symbol, side=pos.side, result=result,
            pnl_pct=round(pnl_pct, 2),
            hold_hours=round(pos.hold_duration_hours(), 1),
            closed_at=datetime.now(timezone.utc).isoformat(),
        )
        self.trade_history.append(record)

        logger.info("Closed %s %s @ $%.2f → %s %+.2f%%",
                     pos.side.upper(), symbol, exit_price, result, pnl_pct)
        return record

    def equity(self, prices: dict[str, float]) -> float:
        """Total equity = cash + sum of position values at current prices."""
        pos_value = 0.0
        for sym, pos in self.positions.items():
            current_price = prices.get(sym, pos.entry_price)
            pnl_pct = pos.unrealized_pnl_pct(current_price)
            pos_value += pos.size_usd * (1 + pnl_pct / 100)
        return self.cash + pos_value

    def exposure_pct(self, prices: dict[str, float]) -> float:
        """Total position value as % of equity."""
        eq = self.equity(prices)
        if eq <= 0:
            return 0.0
        pos_value = sum(p.size_usd for p in self.positions.values())
        return pos_value / eq * 100

    def daily_pnl_pct(self, prices: dict[str, float]) -> float:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._last_daily_reset:
            self.daily_start_equity = self.equity(prices)
            self._last_daily_reset = today
        eq = self.equity(prices)
        if self.daily_start_equity <= 0:
            return 0.0
        return (eq - self.daily_start_equity) / self.daily_start_equity * 100

    def snapshot(self, prices: dict[str, float]) -> dict:
        """Full portfolio state for claude_brain and the HUD."""
        eq = self.equity(prices)
        return {
            "equity_usd": round(eq, 2),
            "daily_pnl_pct": round(self.daily_pnl_pct(prices), 2),
            "open_exposure_pct": round(self.exposure_pct(prices), 1),
            "available_margin_pct": round(100 - self.exposure_pct(prices), 1),
            "position_count": len(self.positions),
        }

    def open_positions_as_dicts(self, prices: dict[str, float]) -> list[dict]:
        return [
            pos.to_dict(prices.get(sym, pos.entry_price))
            for sym, pos in self.positions.items()
        ]

    def recent_trades(self, limit: int = 10) -> list[dict]:
        trades = self.trade_history[-limit:]
        return [
            {"symbol": t.symbol, "side": t.side, "result": t.result,
             "pnl_pct": t.pnl_pct, "hold_hours": t.hold_hours,
             "closed_at": t.closed_at}
            for t in reversed(trades)
        ]
