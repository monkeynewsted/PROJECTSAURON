"""
Sauron — Risk Manager
core/risk_manager.py

The iron gate. Every trade decision — whether from Claude or the signal
engine — must pass through here before execution. This module has
absolute veto power. Claude's opinion is irrelevant to these checks.

Returns a RiskVerdict: approved (with computed size) or rejected (with reason).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from config import RiskConfig

logger = logging.getLogger("sauron.risk")


@dataclass
class RiskVerdict:
    """The output of a risk check."""
    approved: bool
    position_size_usd: float = 0.0    # margin committed (actual capital)
    stop_price: Optional[float] = None
    target_price: Optional[float] = None
    leverage: float = 1.0             # approved leverage multiplier
    reject_reasons: list[str] = None

    def __post_init__(self):
        if self.reject_reasons is None:
            self.reject_reasons = []

    @property
    def notional_usd(self) -> float:
        return self.position_size_usd * self.leverage

    def to_dict(self) -> dict:
        return {
            "approved": self.approved,
            "position_size_usd": round(self.position_size_usd, 2),
            "notional_usd": round(self.notional_usd, 2),
            "leverage": self.leverage,
            "stop_price": self.stop_price,
            "target_price": self.target_price,
            "reject_reasons": self.reject_reasons,
        }


class RiskManager:
    """
    Evaluates whether a proposed trade passes hard risk rules.

    Usage:
        rm = RiskManager(config.risk)
        verdict = rm.evaluate(decision, portfolio_snapshot, prices)
        if verdict.approved:
            execution.place_order(...)
    """

    def __init__(self, risk_config: RiskConfig):
        self.cfg = risk_config
        self._last_loss_time: float = 0.0

    def evaluate(
        self,
        decision: dict,
        portfolio: dict,
        prices: dict[str, float],
        open_position_symbols: list[str],
    ) -> RiskVerdict:
        """
        Run all risk checks against a decision dict (from claude_brain).

        Returns RiskVerdict with approved=True and a computed size, or
        approved=False with a list of reasons.
        """
        reasons: list[str] = []

        action = decision.get("action", "hold")
        symbol = decision.get("top_symbol")
        confidence = decision.get("confidence", 0)
        entry = decision.get("entry_idea")
        stop = decision.get("stop_idea")
        target = decision.get("target_idea")
        direction = decision.get("direction", "neutral")

        # ── Only check actionable trades ─────────────────────
        if action not in ("buy", "sell"):
            return RiskVerdict(approved=False, reject_reasons=["not a trade action"])

        if not symbol:
            reasons.append("no symbol specified")

        # ── 1. Confidence threshold ──────────────────────────
        if confidence < self.cfg.min_confidence:
            reasons.append(f"confidence {confidence} < min {self.cfg.min_confidence}")

        # ── 1b. Short filter — higher bar for shorts ─────────
        if action == "sell":
            if not self.cfg.shorts_enabled:
                reasons.append("shorts disabled")
            elif confidence < self.cfg.short_min_confidence:
                reasons.append(f"short confidence {confidence} < min {self.cfg.short_min_confidence}")

        # ── 2. Daily drawdown kill switch ────────────────────
        daily_pnl = portfolio.get("daily_pnl_pct", 0)
        if daily_pnl <= -self.cfg.max_daily_loss_pct:
            reasons.append(f"daily loss {daily_pnl:.1f}% exceeds limit -{self.cfg.max_daily_loss_pct}%")

        # ── 3. Max positions ─────────────────────────────────
        pos_count = portfolio.get("position_count", 0)
        if pos_count >= self.cfg.max_positions:
            reasons.append(f"{pos_count} positions open (max {self.cfg.max_positions})")

        # ── 4. Duplicate position ────────────────────────────
        if symbol and symbol in open_position_symbols:
            reasons.append(f"already have a position in {symbol}")

        # ── 5. Exposure cap ──────────────────────────────────
        exposure = portfolio.get("open_exposure_pct", 0)
        if exposure >= self.cfg.max_total_exposure_pct:
            reasons.append(f"exposure {exposure:.1f}% >= max {self.cfg.max_total_exposure_pct}%")

        # ── 6. Loss cooldown ─────────────────────────────────
        if self._last_loss_time > 0:
            elapsed = time.time() - self._last_loss_time
            if elapsed < self.cfg.cooldown_after_loss_s:
                remaining = self.cfg.cooldown_after_loss_s - elapsed
                reasons.append(f"loss cooldown: {remaining:.0f}s remaining")

        # ── 7. Price levels validation ───────────────────────
        if entry is None:
            reasons.append("no entry price")
        if stop is None:
            reasons.append("no stop price")

        # Pick thresholds based on trade mode
        source = decision.get("_source", "claude")
        is_scalp = source == "fast_scalp"
        min_stop_floor = self.cfg.scalp_min_stop_pct if is_scalp else self.cfg.min_stop_distance_pct
        min_rr = self.cfg.scalp_min_risk_reward if is_scalp else self.cfg.min_risk_reward

        stop_distance_pct = 0.0
        risk_reward = 0.0

        if entry and stop:
            if direction == "long":
                stop_distance_pct = (entry - stop) / entry * 100
            else:
                stop_distance_pct = (stop - entry) / entry * 100

            if stop_distance_pct <= 0:
                reasons.append("stop is on wrong side of entry")
            elif stop_distance_pct > self.cfg.max_stop_distance_pct:
                reasons.append(f"stop distance {stop_distance_pct:.1f}% > max {self.cfg.max_stop_distance_pct}%")

            # Widen stop if too tight for this mode
            elif stop_distance_pct < min_stop_floor:
                old_stop = stop
                old_dist = stop_distance_pct
                if direction == "long":
                    stop = entry * (1 - min_stop_floor / 100)
                else:
                    stop = entry * (1 + min_stop_floor / 100)
                stop = round(stop, 2)
                stop_distance_pct = min_stop_floor

                # CRITICAL: recompute target to preserve R:R after widening stop.
                # Use tp_multiplier for swing, scalp_tp for scalps.
                if is_scalp:
                    tp_pct = self.cfg.scalp_tp_pct
                else:
                    tp_pct = stop_distance_pct * self.cfg.tp_multiplier
                if direction == "long":
                    target = round(entry * (1 + tp_pct / 100), 2)
                else:
                    target = round(entry * (1 - tp_pct / 100), 2)

                logger.info(
                    "Adjusted %s: stop $%.2f→$%.2f (%.1f%%→%.1f%%), "
                    "target $%.2f→$%.2f (TP=%.1f%%)%s",
                    symbol, old_stop, stop, old_dist, stop_distance_pct,
                    decision.get("target_idea", 0), target, tp_pct,
                    " [scalp]" if is_scalp else "",
                )

            # Risk:reward check — now uses the (possibly recomputed) target
            if target and stop_distance_pct > 0:
                if direction == "long":
                    reward_distance = (target - entry) / entry * 100
                else:
                    reward_distance = (entry - target) / entry * 100

                if reward_distance > 0:
                    risk_reward = reward_distance / stop_distance_pct
                    if risk_reward < min_rr:
                        reasons.append(f"R:R {risk_reward:.1f} < min {min_rr}")

        # ── If any check failed, reject ──────────────────────
        if reasons:
            logger.warning("REJECTED %s %s: %s", action.upper(), symbol, "; ".join(reasons))
            return RiskVerdict(approved=False, reject_reasons=reasons)

        # ── Compute position size ────────────────────────────
        equity = portfolio.get("equity_usd", 0)

        if is_scalp:
            max_size = equity * self.cfg.scalp_position_pct / 100
        else:
            max_size = equity * self.cfg.max_position_pct / 100

        remaining_exposure = self.cfg.max_total_exposure_pct - exposure
        exposure_limited = equity * remaining_exposure / 100
        size = min(max_size, exposure_limited)

        # Scale size by confidence (5 = base, 10 = 2x base)
        confidence_scale = 0.5 + (confidence - self.cfg.min_confidence) / 10
        size = size * min(confidence_scale, 1.0)
        size = round(max(size, 0), 2)

        # ── Compute leverage ─────────────────────────────────
        leverage = self._compute_leverage(
            confidence=confidence,
            is_scalp=is_scalp,
            regime=decision.get("market_regime", "unknown"),
            volume_ratio=decision.get("_volume_ratio", 0),
        )

        # ── Finalize take-profit ─────────────────────────────
        # Use the target from the R:R check (already corrected if stop was widened).
        # Only recompute if target was never set.
        if target and entry:
            target_price = round(target, 2)
            if direction == "long":
                tp_distance_pct = (target_price - entry) / entry * 100
            else:
                tp_distance_pct = (entry - target_price) / entry * 100
        else:
            if is_scalp:
                tp_distance_pct = self.cfg.scalp_tp_pct
            else:
                tp_distance_pct = stop_distance_pct * self.cfg.tp_multiplier
            if direction == "long":
                target_price = round(entry * (1 + tp_distance_pct / 100), 2)
            else:
                target_price = round(entry * (1 - tp_distance_pct / 100), 2)

        actual_rr = tp_distance_pct / stop_distance_pct if stop_distance_pct > 0 else 0
        notional = size * leverage

        logger.info(
            "APPROVED %s %s | margin=$%.0f | %.0fx leverage | notional=$%.0f | "
            "stop=%.1f%% | TP=%.1f%% | R:R=%.1f | conf=%d%s",
            action.upper(), symbol, size, leverage, notional,
            stop_distance_pct, tp_distance_pct, actual_rr, confidence,
            " | SCALP" if is_scalp else "",
        )

        if leverage > 1:
            # Log estimated PnL impact at TP and SL
            pnl_at_tp = size * (tp_distance_pct / 100) * leverage
            pnl_at_sl = size * (stop_distance_pct / 100) * leverage
            logger.info(
                "  Leverage impact: TP=$%+.0f | SL=$-%.0f (on $%.0f margin)",
                pnl_at_tp, pnl_at_sl, size,
            )

        return RiskVerdict(
            approved=True,
            position_size_usd=size,
            stop_price=stop,
            target_price=target_price,
            leverage=leverage,
        )

    def _compute_leverage(
        self,
        confidence: int,
        is_scalp: bool,
        regime: str,
        volume_ratio: float,
    ) -> float:
        """
        Determine safe leverage for a trade.

        Rules:
          - Scalp trades get scalp_leverage (default 3x)
          - Swing trades get swing_leverage (default 1x)
          - NEVER exceed max_leverage (hard cap 5x)
          - Leverage > 1x requires ALL of:
            1. confidence >= leverage_min_confidence
            2. volume_ratio >= leverage_min_volume_ratio
            3. regime is trending (if leverage_require_trend is True)
          - If any guard fails, leverage is clamped to 1x
        """
        # Start with the mode-appropriate leverage
        if is_scalp:
            lev = self.cfg.scalp_leverage
        else:
            lev = self.cfg.swing_leverage

        # If leverage would be > 1x, apply safety guards
        if lev > 1.0:
            guards_pass = True
            reasons = []

            if confidence < self.cfg.leverage_min_confidence:
                guards_pass = False
                reasons.append(f"confidence {confidence} < {self.cfg.leverage_min_confidence}")

            if volume_ratio < self.cfg.leverage_min_volume_ratio and volume_ratio > 0:
                guards_pass = False
                reasons.append(f"volume {volume_ratio:.1f}x < {self.cfg.leverage_min_volume_ratio}x")

            if self.cfg.leverage_require_trend and regime not in ("trending_up", "trending_down"):
                guards_pass = False
                reasons.append(f"regime '{regime}' not trending")

            if not guards_pass:
                logger.info(
                    "Leverage denied (→ 1x): %s", "; ".join(reasons),
                )
                lev = 1.0

        # Hard cap
        lev = min(lev, self.cfg.max_leverage)

        return lev

    def record_loss(self):
        """Called after a losing trade to start the cooldown timer."""
        self._last_loss_time = time.time()
        logger.info("Loss recorded — cooldown started (%ds)", self.cfg.cooldown_after_loss_s)
