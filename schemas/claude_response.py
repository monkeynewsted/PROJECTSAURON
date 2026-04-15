"""
Sauron — Claude Brain Response Schema

Defines the exact JSON contract that Claude must return each cycle.
Python validates every field before the response reaches risk logic.
If validation fails, the cycle falls back to signal-engine-only mode.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ── Enums ────────────────────────────────────────────────────────────────────

class Action(str, Enum):
    BUY = "buy"
    SELL = "sell"
    REDUCE = "reduce"
    EXIT = "exit"
    HOLD = "hold"
    IGNORE = "ignore"


class Direction(str, Enum):
    LONG = "long"
    SHORT = "short"
    NEUTRAL = "neutral"


# ── Candidate Ranking ────────────────────────────────────────────────────────

class CandidateRank(BaseModel):
    """One entry in Claude's ranking of all candidates it was shown."""
    symbol: str = Field(description="Trading pair, e.g. ETH/USDT")
    rank: int = Field(ge=1, description="1 = best opportunity")
    score: float = Field(ge=0.0, le=10.0, description="0-10 conviction score")
    reason: str = Field(max_length=200, description="One-line justification")


# ── Primary Response ─────────────────────────────────────────────────────────

class ClaudeResponse(BaseModel):
    """
    The complete structured output Claude must return every cycle.

    Two modes:
      - Trade decision:  action is buy/sell/reduce/exit, top_symbol is set
      - No-trade:        action is hold/ignore, wait_reason explains why
    """

    # ── Meta ──
    timestamp: str = Field(
        description="ISO-8601 UTC timestamp of this response"
    )
    cycle_id: str = Field(
        description="Echo back the cycle_id from the request"
    )

    # ── Market Read ──
    market_regime: str = Field(
        max_length=50,
        description="Short regime label: trending_up, trending_down, ranging, volatile, capitulation, euphoria"
    )
    summary: str = Field(
        max_length=500,
        description="2-3 sentence market overview for the HUD"
    )

    # ── Top Pick ──
    top_symbol: Optional[str] = Field(
        default=None,
        description="Best candidate symbol, or null if no trade"
    )
    action: Action = Field(
        description="What to do: buy, sell, reduce, exit, hold, ignore"
    )
    direction: Direction = Field(
        description="Directional bias: long, short, neutral"
    )
    confidence: int = Field(
        ge=1, le=10,
        description="1 = no conviction, 10 = maximum conviction"
    )

    # ── Setup Detail ──
    setup_name: Optional[str] = Field(
        default=None,
        max_length=80,
        description="Name of the setup pattern, e.g. 'EMA crossover + volume confirmation'"
    )
    thesis: Optional[str] = Field(
        default=None,
        max_length=400,
        description="Why this trade makes sense right now"
    )
    invalidation_reason: Optional[str] = Field(
        default=None,
        max_length=300,
        description="What would prove this thesis wrong"
    )

    # ── Levels ──
    entry_idea: Optional[float] = Field(
        default=None, ge=0,
        description="Suggested entry price (advisory — risk manager decides final sizing)"
    )
    stop_idea: Optional[float] = Field(
        default=None, ge=0,
        description="Suggested stop-loss price"
    )
    target_idea: Optional[float] = Field(
        default=None, ge=0,
        description="Suggested take-profit price"
    )

    # ── Risk ──
    risk_flags: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Specific risks Claude sees (max 10 items)"
    )

    # ── No-Trade ──
    wait_reason: Optional[str] = Field(
        default=None,
        max_length=300,
        description="If action is hold/ignore, explain why we're sitting out"
    )

    # ── Rankings ──
    ranking_of_candidates: list[CandidateRank] = Field(
        default_factory=list,
        description="All candidates ranked by opportunity quality"
    )

    # ── HUD ──
    notes_for_hud: str = Field(
        max_length=200,
        description="One-liner for the dashboard status bar"
    )

    # ── Validators ──

    @field_validator("confidence")
    @classmethod
    def clamp_confidence(cls, v: int) -> int:
        return max(1, min(10, v))

    @field_validator("risk_flags")
    @classmethod
    def limit_risk_flags(cls, v: list[str]) -> list[str]:
        return v[:10]

    @field_validator("ranking_of_candidates")
    @classmethod
    def limit_rankings(cls, v: list[CandidateRank]) -> list[CandidateRank]:
        return sorted(v, key=lambda c: c.rank)[:20]

    def is_trade(self) -> bool:
        """True if Claude is recommending an actionable trade."""
        return self.action in (Action.BUY, Action.SELL, Action.REDUCE, Action.EXIT)

    def is_wait(self) -> bool:
        """True if Claude says do nothing this cycle."""
        return self.action in (Action.HOLD, Action.IGNORE)

    def validate_trade_completeness(self) -> list[str]:
        """
        Returns a list of warnings if a trade decision is missing fields.
        Does NOT block the trade — risk manager handles that.
        """
        warnings = []
        if not self.is_trade():
            return warnings

        if not self.top_symbol:
            warnings.append("trade decision but top_symbol is null")
        if not self.thesis:
            warnings.append("trade decision but no thesis provided")
        if self.entry_idea is None:
            warnings.append("no entry_idea suggested")
        if self.stop_idea is None:
            warnings.append("no stop_idea suggested")
        if self.target_idea is None:
            warnings.append("no target_idea suggested")
        if not self.invalidation_reason:
            warnings.append("no invalidation_reason — Claude should state what kills the thesis")

        return warnings

    def validate_price_logic(self) -> list[str]:
        """Check that entry/stop/target make directional sense."""
        warnings = []
        if not self.is_trade():
            return warnings
        if self.entry_idea is None:
            return warnings

        if self.direction == Direction.LONG:
            if self.stop_idea is not None and self.stop_idea >= self.entry_idea:
                warnings.append(f"long but stop ({self.stop_idea}) >= entry ({self.entry_idea})")
            if self.target_idea is not None and self.target_idea <= self.entry_idea:
                warnings.append(f"long but target ({self.target_idea}) <= entry ({self.entry_idea})")

        elif self.direction == Direction.SHORT:
            if self.stop_idea is not None and self.stop_idea <= self.entry_idea:
                warnings.append(f"short but stop ({self.stop_idea}) <= entry ({self.entry_idea})")
            if self.target_idea is not None and self.target_idea >= self.entry_idea:
                warnings.append(f"short but target ({self.target_idea}) >= entry ({self.entry_idea})")

        return warnings
