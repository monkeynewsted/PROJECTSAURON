"""
Sauron — Technical Indicators
core/indicators.py

Pure computation. Takes a DataFrame of OHLCV candles, returns indicator
values. No side effects, no state, no exchange calls.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def compute_all(df: pd.DataFrame) -> dict:
    """
    Compute all indicators from an OHLCV DataFrame.

    Expects columns: open, high, low, close, volume
    Returns a flat dict of current (latest bar) indicator values.
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    result = {}

    # ── Trend ────────────────────────────────────────────
    result["ema_12"] = _ema(close, 12).iloc[-1]
    result["ema_26"] = _ema(close, 26).iloc[-1]
    result["ema_50"] = _ema(close, 50).iloc[-1]
    result["ema_cross"] = "bullish" if result["ema_12"] > result["ema_26"] else "bearish"

    # ── Momentum ─────────────────────────────────────────
    result["rsi_14"] = _rsi(close, 14).iloc[-1]
    macd_line, signal_line, histogram = _macd(close)
    result["macd_line"] = macd_line.iloc[-1]
    result["macd_signal"] = signal_line.iloc[-1]
    result["macd_histogram"] = histogram.iloc[-1]

    # ── Volatility ───────────────────────────────────────
    result["atr_14"] = _atr(high, low, close, 14).iloc[-1]
    bb_upper, bb_mid, bb_lower = _bollinger(close, 20, 2)
    result["bb_upper"] = bb_upper.iloc[-1]
    result["bb_lower"] = bb_lower.iloc[-1]
    price = close.iloc[-1]
    bb_range = bb_upper.iloc[-1] - bb_lower.iloc[-1]
    result["bollinger_position"] = (price - bb_lower.iloc[-1]) / bb_range if bb_range > 0 else 0.5

    # ── Volume ───────────────────────────────────────────
    vol_avg = volume.rolling(20).mean().iloc[-1]
    result["volume_ratio_20"] = volume.iloc[-1] / vol_avg if vol_avg > 0 else 1.0

    # ── Support / Resistance (simple pivot-based) ────────
    result["support"] = low.rolling(20).min().iloc[-1]
    result["resistance"] = high.rolling(20).max().iloc[-1]

    # ── Price context ────────────────────────────────────
    result["price"] = price
    result["change_1h"] = _pct_change(close, 4)   # 4 x 15m = 1h
    result["change_4h"] = _pct_change(close, 16)  # 16 x 15m = 4h
    result["change_24h"] = _pct_change(close, 96)  # 96 x 15m = 24h (if available)

    # Round everything for clean output
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()}


def detect_regime(indicators: dict[str, dict]) -> str:
    """
    Determine market regime from aggregated indicator snapshots.

    Takes a dict of {symbol: indicator_dict} and returns one of:
    trending_up, trending_down, ranging, volatile
    """
    if not indicators:
        return "unknown"

    bullish = 0
    bearish = 0
    volatile = 0
    total = len(indicators)

    for sym, ind in indicators.items():
        rsi = ind.get("rsi_14", 50)
        ema_cross = ind.get("ema_cross", "bearish")
        atr = ind.get("atr_14", 0)
        price = ind.get("price", 1)
        atr_pct = (atr / price * 100) if price > 0 else 0

        if ema_cross == "bullish" and rsi > 50:
            bullish += 1
        elif ema_cross == "bearish" and rsi < 50:
            bearish += 1

        if atr_pct > 3:
            volatile += 1

    if volatile > total * 0.5:
        return "volatile"
    if bullish > total * 0.6:
        return "trending_up"
    if bearish > total * 0.6:
        return "trending_down"
    return "ranging"


# ═════════════════════════════════════════════════════════════════
# Private calculation functions
# ═════════════════════════════════════════════════════════════════

def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = _ema(series, fast)
    ema_slow = _ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = _ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _bollinger(series: pd.Series, period: int = 20, std_dev: float = 2.0):
    mid = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower


def _pct_change(series: pd.Series, periods: int) -> float:
    if len(series) <= periods:
        return 0.0
    old = series.iloc[-periods - 1]
    new = series.iloc[-1]
    return ((new - old) / old * 100) if old != 0 else 0.0
