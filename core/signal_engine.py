"""
Sauron — Signal Engine
core/signal_engine.py

Scans indicator snapshots for actionable setups. Returns candidate
dicts in the exact shape claude_brain.build_prompt() expects.

Each detector is a simple function: indicators in, candidate out or None.
No ML, no Claude — pure pattern matching.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger("sauron.signals")


def scan_for_setups(
    symbol: str,
    timeframe: str,
    indicators: dict,
) -> list[dict]:
    """
    Run all detectors against one symbol's indicators.
    Returns a list of candidate setup dicts (may be empty).
    """
    candidates = []
    price = indicators.get("price", 0)

    detectors = [
        _detect_ema_crossover,
        _detect_rsi_extreme,
        _detect_bollinger_squeeze,
        _detect_volume_breakout,
    ]

    for detect_fn in detectors:
        candidate = detect_fn(symbol, timeframe, price, indicators)
        if candidate:
            candidates.append(candidate)
            logger.info("Setup detected: %s on %s (%s)", candidate["setup_type"], symbol, timeframe)

    return candidates


def scan_all_symbols(
    all_indicators: dict[str, dict],
    timeframe: str,
) -> list[dict]:
    """
    Scan all symbols and return a flat list of candidates,
    sorted by signal_strength descending.
    """
    all_candidates = []
    for symbol, indicators in all_indicators.items():
        setups = scan_for_setups(symbol, timeframe, indicators)
        all_candidates.extend(setups)

    all_candidates.sort(key=lambda c: c["signal_strength"], reverse=True)
    return all_candidates


# ═════════════════════════════════════════════════════════════════
# Detectors — each returns a candidate dict or None
# ═════════════════════════════════════════════════════════════════

def _make_candidate(
    symbol: str,
    timeframe: str,
    price: float,
    setup_type: str,
    strength: float,
    indicators: dict,
) -> dict:
    """Build a candidate dict in the shape claude_brain expects."""
    return {
        "symbol": symbol,
        "setup_type": setup_type,
        "timeframe": timeframe,
        "price": price,
        "signal_strength": round(min(1.0, max(0.0, strength)), 2),
        "indicators": {
            "rsi_14": indicators.get("rsi_14"),
            "ema_12": indicators.get("ema_12"),
            "ema_26": indicators.get("ema_26"),
            "atr_14": indicators.get("atr_14"),
            "volume_ratio_20": indicators.get("volume_ratio_20"),
            "macd_histogram": indicators.get("macd_histogram"),
            "bollinger_position": indicators.get("bollinger_position"),
            "support": indicators.get("support"),
            "resistance": indicators.get("resistance"),
        },
    }


def _detect_ema_crossover(
    symbol: str, timeframe: str, price: float, ind: dict
) -> Optional[dict]:
    """EMA 12/26 crossover with RSI confirmation."""
    ema12 = ind.get("ema_12")
    ema26 = ind.get("ema_26")
    rsi = ind.get("rsi_14")

    if ema12 is None or ema26 is None or rsi is None:
        return None

    cross = ind.get("ema_cross", "")

    # Bullish crossover: EMA12 above EMA26, RSI not overbought
    if cross == "bullish" and 40 < rsi < 70:
        spread = (ema12 - ema26) / ema26 * 100
        if 0.05 < spread < 2.0:  # fresh cross, not too extended
            strength = min(1.0, 0.5 + spread * 0.2 + (rsi - 40) / 60)
            return _make_candidate(symbol, timeframe, price,
                                   "ema_crossover_bullish", strength, ind)

    # Bearish crossover: EMA12 below EMA26, RSI not oversold
    if cross == "bearish" and 30 < rsi < 60:
        spread = (ema26 - ema12) / ema26 * 100
        if 0.05 < spread < 2.0:
            strength = min(1.0, 0.5 + spread * 0.2 + (60 - rsi) / 60)
            return _make_candidate(symbol, timeframe, price,
                                   "ema_crossover_bearish", strength, ind)

    return None


def _detect_rsi_extreme(
    symbol: str, timeframe: str, price: float, ind: dict
) -> Optional[dict]:
    """RSI oversold bounce / overbought fade."""
    rsi = ind.get("rsi_14")
    if rsi is None:
        return None

    # Oversold bounce — RSI coming up from below 30
    if rsi < 30:
        strength = (30 - rsi) / 30 * 0.8  # stronger when more oversold
        return _make_candidate(symbol, timeframe, price,
                               "rsi_oversold_bounce", strength, ind)

    # Overbought fade — RSI above 70
    if rsi > 70:
        strength = (rsi - 70) / 30 * 0.8
        return _make_candidate(symbol, timeframe, price,
                               "rsi_overbought_fade", strength, ind)

    return None


def _detect_bollinger_squeeze(
    symbol: str, timeframe: str, price: float, ind: dict
) -> Optional[dict]:
    """Bollinger band squeeze breakout."""
    bb_pos = ind.get("bollinger_position")
    vol_ratio = ind.get("volume_ratio_20")
    atr = ind.get("atr_14")

    if bb_pos is None or atr is None:
        return None

    atr_pct = (atr / price * 100) if price > 0 else 0

    # Low volatility (tight bands) + price breaking out + volume
    if atr_pct < 2.0:  # bands are tight
        vol_bonus = min(0.3, ((vol_ratio or 1) - 1) * 0.2)

        if bb_pos > 0.85:  # breaking above upper band
            strength = 0.5 + vol_bonus + (bb_pos - 0.85) * 3
            return _make_candidate(symbol, timeframe, price,
                                   "bb_squeeze_breakout_up", strength, ind)

        if bb_pos < 0.15:  # breaking below lower band
            strength = 0.5 + vol_bonus + (0.15 - bb_pos) * 3
            return _make_candidate(symbol, timeframe, price,
                                   "bb_squeeze_breakout_down", strength, ind)

    return None


def _detect_volume_breakout(
    symbol: str, timeframe: str, price: float, ind: dict
) -> Optional[dict]:
    """Unusual volume with directional momentum."""
    vol_ratio = ind.get("volume_ratio_20")
    macd_hist = ind.get("macd_histogram")
    rsi = ind.get("rsi_14")

    if vol_ratio is None or vol_ratio < 2.0:
        return None  # need at least 2x average volume
    if macd_hist is None or rsi is None:
        return None

    direction = "bullish" if macd_hist > 0 and rsi > 50 else "bearish"
    strength = min(1.0, 0.4 + (vol_ratio - 2) * 0.15 + abs(macd_hist) * 0.01)

    return _make_candidate(symbol, timeframe, price,
                           f"volume_breakout_{direction}", strength, ind)
