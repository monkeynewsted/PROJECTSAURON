"""
Sauron — Execution Layer
core/execution.py

Places and manages orders. Paper trading by default — simulates fills
instantly at the requested price. Live mode sends real orders via ccxt.

Trade management each cycle:
  1. Skip positions younger than min_hold_minutes
  2. Check take-profit (close at target)
  3. Update trailing stop (move toward peak)
  4. Check stop-loss (close at stop)

Never called directly by Claude. Only called after risk_manager approves.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from config import CONFIG
from core.portfolio import Portfolio
from core.risk_manager import RiskVerdict

logger = logging.getLogger("sauron.exec")


class Execution:
    """
    Handles order placement and position management.

    Usage:
        exe = Execution(portfolio, paper=True)
        result = exe.open_trade(decision, verdict, current_price)
        result = exe.close_trade(symbol, current_price, reason)
    """

    def __init__(self, portfolio: Portfolio, paper: bool = True):
        self.portfolio = portfolio
        self.paper = paper

    def open_trade(
        self,
        decision: dict,
        verdict: RiskVerdict,
        current_price: float,
    ) -> dict:
        """
        Execute an approved trade.

        Returns a result dict logged by decision_log.
        """
        symbol = decision["top_symbol"]
        side = "long" if decision["action"] == "buy" else "short"
        entry_price = decision.get("entry_idea", current_price)

        if self.paper:
            leverage = verdict.leverage
            success = self.portfolio.open_position(
                symbol=symbol,
                side=side,
                size_usd=verdict.position_size_usd,
                entry_price=entry_price,
                stop_price=verdict.stop_price,
                leverage=leverage,
            )
            if success and symbol in self.portfolio.positions:
                pos = self.portfolio.positions[symbol]
                pos.peak_price = entry_price
                pos.target_price = verdict.target_price
                if pos.stop_price and entry_price > 0:
                    if side == "long":
                        pos.initial_stop_dist_pct = (entry_price - pos.stop_price) / entry_price
                    else:
                        pos.initial_stop_dist_pct = (pos.stop_price - entry_price) / entry_price
                logger.info(
                    "Position opened: %s %s margin=$%.0f (%.0fx → notional=$%.0f) @ $%.2f | stop=$%.2f | TP=$%.2f",
                    side.upper(), symbol, verdict.position_size_usd, leverage,
                    verdict.notional_usd, entry_price,
                    verdict.stop_price or 0, verdict.target_price or 0,
                )
            return {
                "executed": success,
                "mode": "paper",
                "symbol": symbol,
                "side": side,
                "size_usd": verdict.position_size_usd,
                "leverage": leverage,
                "notional_usd": verdict.notional_usd,
                "entry_price": entry_price,
                "stop_price": verdict.stop_price,
                "target_price": verdict.target_price,
            }
        else:
            # Live trading placeholder — not implemented yet
            logger.error("Live trading not yet implemented")
            return {"executed": False, "mode": "live", "error": "not implemented"}

    def close_trade(
        self,
        symbol: str,
        current_price: float,
        reason: str = "manual",
    ) -> Optional[dict]:
        """Close a position at current price."""
        record = self.portfolio.close_position(symbol, current_price)
        if record:
            logger.info("Trade closed: %s — %s (%.2f%%)", symbol, reason, record.pnl_pct)
            return {
                "executed": True,
                "mode": "paper" if self.paper else "live",
                "symbol": symbol,
                "exit_price": current_price,
                "result": record.result,
                "pnl_pct": record.pnl_pct,
                "reason": reason,
            }
        return None

    def check_stops(self, prices: dict[str, float]) -> list[dict]:
        """
        For each open position, in order:
          1. Skip if position is younger than min_hold_minutes (grace period)
          2. Check take-profit — close at target if hit
          3. Update trailing stop — move toward peak price
          4. Check stop-loss — close at stop if hit

        The min_hold grace period gives the trade time to breathe.
        During the grace period, only a catastrophic move (2x stop distance)
        triggers an emergency exit.
        """
        closed = []
        min_hold_s = CONFIG.risk.min_hold_minutes * 60

        for symbol, pos in list(self.portfolio.positions.items()):
            current = prices.get(symbol, pos.entry_price)

            if pos.stop_price is None or pos.entry_price == 0:
                continue

            age_s = time.time() - pos.opened_at
            in_grace = age_s < min_hold_s

            # ── Get original stop distance ───────────────────
            stop_dist_pct = pos.initial_stop_dist_pct
            if stop_dist_pct is None or stop_dist_pct <= 0:
                if pos.side == "long":
                    stop_dist_pct = (pos.entry_price - pos.stop_price) / pos.entry_price
                else:
                    stop_dist_pct = (pos.stop_price - pos.entry_price) / pos.entry_price
                if stop_dist_pct <= 0:
                    stop_dist_pct = None

            # ── Grace period: only emergency exit ────────────
            if in_grace:
                # Emergency exit: price moved 2x the stop distance against us
                if stop_dist_pct and stop_dist_pct > 0:
                    emergency_dist = stop_dist_pct * 2
                    if pos.side == "long":
                        emergency_price = pos.entry_price * (1 - emergency_dist)
                    else:
                        emergency_price = pos.entry_price * (1 + emergency_dist)

                    emergency_hit = False
                    if pos.side == "long" and current <= emergency_price:
                        emergency_hit = True
                    elif pos.side == "short" and current >= emergency_price:
                        emergency_hit = True

                    if emergency_hit:
                        result = self.close_trade(symbol, current, reason="emergency_exit")
                        if result:
                            logger.warning(
                                "EMERGENCY EXIT %s — %.1f%% adverse in grace period",
                                symbol, abs(pos.unrealized_pnl_pct(current)),
                            )
                            closed.append(result)
                # During grace, skip normal TP/trail/stop
                continue

            # ── Take-profit check ────────────────────────────
            if pos.target_price is not None:
                tp_hit = False
                if pos.side == "long" and current >= pos.target_price:
                    tp_hit = True
                elif pos.side == "short" and current <= pos.target_price:
                    tp_hit = True
                if tp_hit:
                    result = self.close_trade(symbol, pos.target_price, reason="take_profit")
                    if result:
                        logger.info("Take profit hit: %s @ $%.2f", symbol, pos.target_price)
                        closed.append(result)
                    continue  # don't also check stop

            # ── Update peak price ────────────────────────────
            if pos.peak_price is None:
                pos.peak_price = pos.entry_price

            if pos.side == "long" and current > pos.peak_price:
                pos.peak_price = current
            elif pos.side == "short" and current < pos.peak_price:
                pos.peak_price = current

            # ── Trail the stop ───────────────────────────────
            if stop_dist_pct is not None and stop_dist_pct > 0:
                if pos.side == "long":
                    trailed_stop = pos.peak_price * (1 - stop_dist_pct)
                    if trailed_stop > pos.stop_price:
                        old_stop = pos.stop_price
                        pos.stop_price = round(trailed_stop, 2)
                        if pos.stop_price != old_stop:
                            logger.info(
                                "Trailing stop %s: $%.2f → $%.2f (peak=$%.2f)",
                                symbol, old_stop, pos.stop_price, pos.peak_price,
                            )
                else:
                    trailed_stop = pos.peak_price * (1 + stop_dist_pct)
                    if trailed_stop < pos.stop_price:
                        old_stop = pos.stop_price
                        pos.stop_price = round(trailed_stop, 2)
                        if pos.stop_price != old_stop:
                            logger.info(
                                "Trailing stop %s: $%.2f → $%.2f (peak=$%.2f)",
                                symbol, old_stop, pos.stop_price, pos.peak_price,
                            )

            # ── Check stop-loss ──────────────────────────────
            hit = False
            if pos.side == "long" and current <= pos.stop_price:
                hit = True
            elif pos.side == "short" and current >= pos.stop_price:
                hit = True

            if hit:
                result = self.close_trade(symbol, pos.stop_price, reason="trailing_stop_hit")
                if result:
                    closed.append(result)

        return closed
