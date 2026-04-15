"""
Sauron — Configuration
config.py

All tunable parameters in one place. Risk limits, watched symbols,
timeframes, exchange settings. Change behavior here, not in module code.

Loads secrets from environment variables, everything else is hardcoded
so the bot's behavior is always reproducible from this file alone.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExchangeConfig:
    # bybit public endpoints work globally without keys or sandbox
    name: str = field(default_factory=lambda: os.environ.get("EXCHANGE_NAME", "bybit"))
    sandbox: bool = False  # False for public-data-only mode
    api_key: str = field(default_factory=lambda: os.environ.get("EXCHANGE_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: os.environ.get("EXCHANGE_API_SECRET", ""))
    # Fallback chain if the primary exchange is geo-blocked or down
    fallbacks: list[str] = field(default_factory=lambda: ["kraken", "okx", "binance"])


@dataclass(frozen=True)
class RiskConfig:
    """Hard limits. These are LAW — Claude cannot override any of them."""
    max_position_pct: float = 10.0       # max % of equity in a single position
    max_total_exposure_pct: float = 40.0 # max % of equity across all positions
    max_daily_loss_pct: float = 5.0      # daily drawdown kill switch
    max_positions: int = 4               # max concurrent open positions
    min_confidence: int = 5              # ignore Claude decisions below this
    max_stop_distance_pct: float = 5.0   # reject stops wider than this
    min_stop_distance_pct: float = 1.5   # FLOOR — widen Claude's stop if tighter than this
    min_risk_reward: float = 1.5         # reject setups with R:R below this
    cooldown_after_loss_s: int = 300     # 5 min pause after a loss

    # ── Trade management ─────────────────────────────────
    min_hold_minutes: int = 30           # no stop/trail checks until this time passes
    tp_multiplier: float = 2.0           # take-profit at stop_distance * this multiplier
    short_min_confidence: int = 7        # shorts need higher conviction than longs
    shorts_enabled: bool = True          # set False to disable shorts entirely

    # ── Fast signal / scalp mode ─────────────────────────
    fast_signals_enabled: bool = True    # allow trades without waiting for Claude
    fast_signal_min_strength: float = 0.8  # only fire on very strong signals
    scalp_mode_enabled: bool = False     # enable tighter TP/SL for scalping
    scalp_tp_pct: float = 1.0           # scalp take-profit %
    scalp_sl_pct: float = 0.5           # scalp stop-loss %
    scalp_min_stop_pct: float = 0.3     # scalp allows tighter stops than swing
    scalp_min_risk_reward: float = 1.5  # scalp R:R floor
    scalp_min_volume_ratio: float = 2.5  # volume must be 2.5x avg to scalp
    scalp_min_atr_pct: float = 1.0      # ATR must be > 1% of price for scalp
    scalp_max_positions: int = 2         # max positions in scalp mode
    scalp_position_pct: float = 5.0     # smaller position size for scalps

    # ── Leverage ─────────────────────────────────────────
    # Leverage multiplies notional exposure while margin stays the same.
    # $1000 margin at 3x = $3000 notional. PnL is on the $3000.
    swing_leverage: float = 1.0          # 1x = no leverage for normal swings
    scalp_leverage: float = 3.0          # 3x for scalps (small TP needs amplification)
    max_leverage: float = 5.0            # hard ceiling — NEVER exceed this
    leverage_min_confidence: int = 6     # no leverage below this confidence
    leverage_min_volume_ratio: float = 1.5  # need volume confirmation for leverage
    leverage_require_trend: bool = True  # leverage only when regime is trending


@dataclass(frozen=True)
class BotConfig:
    """Top-level configuration."""
    # Symbols
    watchlist: list[str] = field(default_factory=lambda: [
        "BTC/USDT", "ETH/USDT", "SOL/USDT",
        "AVAX/USDT", "LINK/USDT", "DOGE/USDT",
    ])

    # Timing
    cycle_interval_s: int = 60           # seconds between cycles
    timeframe: str = "15m"               # primary candle timeframe
    candle_lookback: int = 100           # how many candles to fetch

    # Paper vs live
    paper_trading: bool = True

    # Sub-configs
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)

    # Starting equity for paper trading
    paper_equity_usd: float = 10_000.0


# Singleton — import this everywhere
CONFIG = BotConfig()
