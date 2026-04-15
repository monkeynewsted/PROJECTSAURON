"""
Sauron — Fast Signal System
core/fast_signals.py

Local deterministic signals that can trigger trades IMMEDIATELY
without waiting for Claude. Runs in <1ms on cached indicators.

Two modes:
  - Swing: normal TP/SL from risk config, requires very strong signal
  - Scalp: tight TP/SL (0.5-1%), high frequency, needs volume + volatility

Claude is NOT in the loop for fast signals. The risk manager still
validates everything — fast signals just skip the 5-10s Claude API call.

The decision dict matches the exact same shape as claude_brain output
so the rest of the pipeline (risk manager, execution, logging) works
unchanged.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from config import RiskConfig

logger = logging.getLogger("sauron.fast")


def evaluate_fast_signals(
    all_indicators: dict[str, dict],
    regime: str,
    open_position_symbols: list[str],
    risk_cfg: RiskConfig,
) -> Optional[dict]:
    """
    Scan all symbols for an immediate trade opportunity.

    Returns a decision dict (same shape as claude_brain) or None.
    Only fires on very high-confidence, multi-signal-confirmed setups.
    """
    if not risk_cfg.fast_signals_enabled:
        return None

    for symbol, ind in all_indicators.items():
        # Don't stack on existing positions
        if symbol in open_position_symbols:
            continue

        # Check for scalp opportunity first (tighter conditions)
        if risk_cfg.scalp_mode_enabled:
            scalp = _check_scalp(symbol, ind, regime, risk_cfg)
            if scalp:
                return scalp

        # Then check for fast swing entry
        swing = _check_fast_swing(symbol, ind, regime, risk_cfg)
        if swing:
            return swing

    return None


def _check_fast_swing(
    symbol: str,
    ind: dict,
    regime: str,
    cfg: RiskConfig,
) -> Optional[dict]:
    """
    Fast swing signal — fires WITHOUT Claude when all conditions align:
      1. Regime is trending_up
      2. EMA 12 > EMA 26 > EMA 50 (stacked bullish)
      3. RSI between 45-65 (momentum but not overbought)
      4. MACD histogram positive and rising
      5. Volume > 1.5x average
      6. Price above support

    This is intentionally strict — it's a "no-brainer" setup.
    """
    if regime != "trending_up":
        return None

    price = ind.get("price", 0)
    ema12 = ind.get("ema_12", 0)
    ema26 = ind.get("ema_26", 0)
    ema50 = ind.get("ema_50", 0)
    rsi = ind.get("rsi_14", 50)
    macd_hist = ind.get("macd_histogram", 0)
    vol_ratio = ind.get("volume_ratio_20", 1)
    atr = ind.get("atr_14", 0)
    support = ind.get("support", 0)

    if not all([price, ema12, ema26, ema50, atr]):
        return None

    # All EMAs stacked bullish
    if not (ema12 > ema26 > ema50):
        return None

    # RSI in sweet spot — momentum confirmed but not overbought
    if not (45 < rsi < 65):
        return None

    # MACD momentum positive
    if macd_hist <= 0:
        return None

    # Volume confirmation
    if vol_ratio < 1.5:
        return None

    # Price above support
    if price < support:
        return None

    # Compute signal strength
    ema_spread = (ema12 - ema26) / ema26 * 100  # how far apart EMAs are
    strength = min(1.0, 0.5 + ema_spread * 0.1 + (vol_ratio - 1) * 0.15 + (rsi - 45) / 40)

    if strength < cfg.fast_signal_min_strength:
        return None

    # Build the decision
    stop = round(price - 1.5 * atr, 2)
    stop_dist_pct = (price - stop) / price * 100
    target = round(price + stop_dist_pct * cfg.tp_multiplier / 100 * price, 2)

    logger.info(
        "FAST SWING: %s BUY @ $%.2f | strength=%.2f | RSI=%.0f | vol=%.1fx | EMA stacked",
        symbol, price, strength, rsi, vol_ratio,
    )

    return _build_decision(
        cycle_id=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        symbol=symbol,
        price=price,
        stop=stop,
        target=target,
        confidence=6,
        setup_name="fast_ema_stack",
        thesis=f"Fast signal: EMAs stacked bullish, RSI {rsi:.0f}, volume {vol_ratio:.1f}x, MACD positive.",
        regime=regime,
        source="fast_swing",
        strength=strength,
    )


def _check_scalp(
    symbol: str,
    ind: dict,
    regime: str,
    cfg: RiskConfig,
) -> Optional[dict]:
    """
    Scalp signal — very short-term, tight TP/SL, needs:
      1. High volatility (ATR > scalp_min_atr_pct of price)
      2. Volume spike (> scalp_min_volume_ratio)
      3. Strong directional momentum (RSI > 55, MACD positive)
      4. Trending regime
    """
    if regime not in ("trending_up", "volatile"):
        return None

    price = ind.get("price", 0)
    atr = ind.get("atr_14", 0)
    vol_ratio = ind.get("volume_ratio_20", 1)
    rsi = ind.get("rsi_14", 50)
    macd_hist = ind.get("macd_histogram", 0)
    ema12 = ind.get("ema_12", 0)
    ema26 = ind.get("ema_26", 0)

    if not all([price, atr]):
        return None

    # Volatility check — need enough movement to scalp
    atr_pct = (atr / price) * 100
    if atr_pct < cfg.scalp_min_atr_pct:
        return None

    # Volume must be spiking
    if vol_ratio < cfg.scalp_min_volume_ratio:
        return None

    # Momentum confirmation
    if rsi < 55 or macd_hist <= 0:
        return None

    # Trend confirmation
    if ema12 <= ema26:
        return None

    # Scalp-specific TP/SL
    stop = round(price * (1 - cfg.scalp_sl_pct / 100), 2)
    target = round(price * (1 + cfg.scalp_tp_pct / 100), 2)

    logger.info(
        "FAST SCALP: %s BUY @ $%.2f | ATR=%.1f%% | vol=%.1fx | RSI=%.0f | TP=%.1f%% SL=%.1f%%",
        symbol, price, atr_pct, vol_ratio, rsi, cfg.scalp_tp_pct, cfg.scalp_sl_pct,
    )

    return _build_decision(
        cycle_id=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        symbol=symbol,
        price=price,
        stop=stop,
        target=target,
        confidence=5,
        setup_name="fast_scalp",
        thesis=f"Scalp: ATR {atr_pct:.1f}%, volume {vol_ratio:.1f}x spike, RSI {rsi:.0f}, momentum strong.",
        regime=regime,
        source="fast_scalp",
        strength=min(1.0, vol_ratio / 3 + atr_pct / 3),
    )


def _build_decision(
    cycle_id: str,
    symbol: str,
    price: float,
    stop: float,
    target: float,
    confidence: int,
    setup_name: str,
    thesis: str,
    regime: str,
    source: str,
    strength: float,
) -> dict:
    """Build a decision dict matching claude_brain output shape."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cycle_id": cycle_id,
        "market_regime": regime,
        "summary": f"Fast signal: {setup_name} on {symbol}",
        "top_symbol": symbol,
        "action": "buy",
        "direction": "long",
        "confidence": confidence,
        "setup_name": setup_name,
        "thesis": thesis,
        "invalidation_reason": f"Price below ${stop:.2f}",
        "entry_idea": price,
        "stop_idea": stop,
        "target_idea": target,
        "risk_flags": ["fast_signal", f"source:{source}"],
        "wait_reason": None,
        "ranking_of_candidates": [],
        "notes_for_hud": f"Fast {source}: {symbol} @ ${price:,.2f}",
        "_valid": False,
        "_warnings": ["fast_signal_mode"],
        "_is_trade": True,
        "_is_wait": False,
        "_source": source,
        "_signal_strength": strength,
    }


def detect_market_mode(all_indicators: dict[str, dict]) -> str:
    """
    Classify current market into a mode for strategy selection.

    Returns: "trending", "volatile", "choppy", or "quiet"
    Used by pipeline to decide whether scalp mode should activate.
    """
    if not all_indicators:
        return "quiet"

    avg_atr_pct = 0
    avg_vol_ratio = 0
    bullish_count = 0
    total = len(all_indicators)

    for sym, ind in all_indicators.items():
        price = ind.get("price", 1)
        atr = ind.get("atr_14", 0)
        avg_atr_pct += (atr / price * 100) if price > 0 else 0
        avg_vol_ratio += ind.get("volume_ratio_20", 1)
        if ind.get("ema_cross") == "bullish":
            bullish_count += 1

    avg_atr_pct /= max(total, 1)
    avg_vol_ratio /= max(total, 1)
    trend_pct = bullish_count / max(total, 1)

    # High volatility + volume → volatile (good for scalps)
    if avg_atr_pct > 1.5 and avg_vol_ratio > 2.0:
        return "volatile"

    # Strong directional agreement → trending (good for swings)
    if trend_pct > 0.7 or trend_pct < 0.3:
        return "trending"

    # Low volatility, low volume → quiet
    if avg_atr_pct < 0.5 and avg_vol_ratio < 1.2:
        return "quiet"

    return "choppy"
