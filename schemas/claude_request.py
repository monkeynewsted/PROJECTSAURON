"""
Sauron — Claude Brain Request Schema

Defines the structured context packet Python sends to Claude each cycle.
This is the "briefing" — everything Claude needs to make a decision,
and nothing it doesn't.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ── Building Blocks ──────────────────────────────────────────────────────────

class IndicatorSnapshot(BaseModel):
    rsi_14: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None
    atr_14: Optional[float] = None
    volume_ratio_20: Optional[float] = Field(
        default=None, description="Current volume / 20-period avg volume"
    )
    funding_rate: Optional[float] = None
    macd_histogram: Optional[float] = None
    bollinger_position: Optional[float] = Field(
        default=None, description="0.0 = lower band, 1.0 = upper band"
    )


class CandidateSetup(BaseModel):
    symbol: str
    setup_type: str = Field(description="e.g. ema_crossover_bullish, rsi_oversold_bounce")
    timeframe: str = Field(description="e.g. 1h, 4h, 1d")
    price: float
    indicators: IndicatorSnapshot
    signal_strength: float = Field(ge=0.0, le=1.0)


class OpenPosition(BaseModel):
    symbol: str
    side: str = Field(description="long or short")
    size_usd: float
    entry_price: float
    current_price: float
    unrealized_pnl_pct: float
    hold_duration_hours: float
    stop_price: Optional[float] = None


class RecentTrade(BaseModel):
    symbol: str
    side: str
    result: str = Field(description="win, loss, breakeven")
    pnl_pct: float
    hold_hours: float
    closed_at: str


class PortfolioSnapshot(BaseModel):
    total_equity_usd: float
    open_positions: list[OpenPosition] = Field(default_factory=list)
    available_margin_pct: float
    daily_pnl_pct: float
    open_exposure_pct: float


class MarketContext(BaseModel):
    regime: str = Field(description="trending_up, trending_down, ranging, volatile")
    btc_dominance: Optional[float] = None
    total_market_cap_change_24h_pct: Optional[float] = None
    fear_greed_index: Optional[int] = None


# ── Full Request ─────────────────────────────────────────────────────────────

class ClaudeRequest(BaseModel):
    """
    The complete context packet sent to Claude each cycle.
    Python builds this from live market data — Claude never fetches its own data.
    """
    cycle_id: str = Field(description="Unique cycle identifier, ISO-8601 timestamp")
    portfolio: PortfolioSnapshot
    market_context: MarketContext
    candidates: list[CandidateSetup] = Field(default_factory=list)
    recent_trades: list[RecentTrade] = Field(default_factory=list, max_length=10)


# ── Compact Request (cheaper/faster calls) ───────────────────────────────────

class CompactCandidate(BaseModel):
    """Stripped-down candidate for fast-mode cycles."""
    symbol: str
    setup_type: str
    price: float
    rsi: Optional[float] = None
    signal_strength: float


class CompactRequest(BaseModel):
    """
    Minimal context for cheaper/faster repeated calls.
    Use when you want Claude's quick read without full indicator detail.
    Saves ~40-60% tokens vs full ClaudeRequest.
    """
    cycle_id: str
    equity_usd: float
    open_exposure_pct: float
    regime: str
    daily_pnl_pct: float
    candidates: list[CompactCandidate] = Field(default_factory=list)
    open_positions_count: int = 0
    note: str = Field(
        default="",
        max_length=200,
        description="Optional one-liner for extra context"
    )
