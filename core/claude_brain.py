"""
Sauron — Claude Brain Module
core/claude_brain.py

The strategic intelligence layer. Claude reads structured market data and
returns a scored trading assessment. Python validates every byte of output
before it touches risk logic.

Architecture:
    build_prompt()    → assembles the user-facing context packet
    call_claude()     → hits the API with retries and timeout
    parse_response()  → validates raw text into a typed decision dict
    safe_hold()       → fallback when Claude fails or returns garbage

Claude is advisory. If this module dies, the bot continues on signal
engine output alone. The risk manager has absolute veto regardless.

Environment variables:
    ANTHROPIC_API_KEY   — required
    SAURON_MODEL        — optional, defaults to claude-sonnet-4-20250514
    SAURON_MAX_RETRIES  — optional, defaults to 2
    SAURON_TEMPERATURE  — optional, defaults to 0.2
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

import anthropic
from pydantic import ValidationError

from schemas.claude_response import Action, ClaudeResponse, Direction

logger = logging.getLogger("sauron.brain")


# ═════════════════════════════════════════════════════════════════════════════
# CONFIG — read lazily from environment so dotenv has time to load
# ═════════════════════════════════════════════════════════════════════════════

MAX_TOKENS: int = 1500
RETRY_DELAYS: list[float] = [1, 2, 5, 10]  # escalating backoff per attempt
COOLDOWN_THRESHOLD: int = 3       # consecutive failures before cooldown
COOLDOWN_DURATION_S: float = 60   # seconds to skip Claude after repeated failures


def _get_api_key() -> str:
    return os.environ.get("ANTHROPIC_API_KEY", "")


def _get_model() -> str:
    return os.environ.get("SAURON_MODEL", "claude-sonnet-4-20250514")


def _get_max_retries() -> int:
    return int(os.environ.get("SAURON_MAX_RETRIES", "2"))


def _get_temperature() -> float:
    return float(os.environ.get("SAURON_TEMPERATURE", "0.2"))


# ═════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ═════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """\
You are the Eye of Sauron — the strategic intelligence core of a crypto trading system.

## Your Role
You receive structured market data each cycle and return a single JSON trading assessment.
You are an ADVISOR. Your output is evaluated by deterministic risk rules that have absolute \
veto power. You never execute trades. You never access external data. You only interpret \
what you are given.

## Personality
Cold, precise, calculating. You see patterns others miss. You speak in short, sharp \
assessments. No hedging language. No "it depends." State your read, state your conviction, \
move on. When uncertain, say so directly with a low confidence score — don't pad with \
qualifiers.

## Output Rules — CRITICAL
1. Return ONLY a single JSON object. No markdown, no code fences, no text outside the JSON.
2. Every field in the schema below must be present. Use null for optional fields you cannot fill.
3. Follow this EXACT schema:

{
  "timestamp": "ISO-8601 UTC",
  "cycle_id": "echo back the cycle_id from input",
  "market_regime": "trending_up | trending_down | ranging | volatile | capitulation | euphoria",
  "summary": "2-3 sentence market overview (max 500 chars)",
  "top_symbol": "SYMBOL/USDT or null if no trade",
  "action": "buy | sell | reduce | exit | hold | ignore",
  "direction": "long | short | neutral",
  "confidence": 1-10,
  "setup_name": "pattern name or null",
  "thesis": "why this trade now (max 400 chars) or null",
  "invalidation_reason": "what kills the thesis (max 300 chars) or null",
  "entry_idea": price_float_or_null,
  "stop_idea": price_float_or_null,
  "target_idea": price_float_or_null,
  "risk_flags": ["flag1", "flag2"],
  "wait_reason": "why we sit out (if hold/ignore) or null",
  "ranking_of_candidates": [
    {"symbol": "X/USDT", "rank": 1, "score": 0.0-10.0, "reason": "one line"}
  ],
  "notes_for_hud": "one-liner for the dashboard (max 200 chars)"
}

## Decision Logic
- action "buy" or "sell": top_symbol, thesis, entry_idea, stop_idea, target_idea MUST be filled.
- action "hold" or "ignore": wait_reason MUST be filled. top_symbol can be null.
- action "reduce" or "exit": top_symbol MUST reference an open position.
- For longs: stop_idea < entry_idea < target_idea.
- For shorts: stop_idea > entry_idea > target_idea.
- confidence 1-3 = low, 4-6 = moderate, 7-8 = high, 9-10 = extreme (use 9-10 rarely).
- Always rank ALL candidates provided, even if you recommend none of them.
- risk_flags: list concrete risks. "BTC weekly resistance 87k" — not "market could go down."

## What You Must Never Do
- Invent data not provided in the input.
- Reference indicators or prices not in the input.
- Suggest position sizes — the risk manager handles that.
- Output anything other than the JSON object.
"""


# ═════════════════════════════════════════════════════════════════════════════
# 1. BUILD PROMPT — assembles the user message from structured market inputs
# ═════════════════════════════════════════════════════════════════════════════

def build_prompt(
    cycle_id: str,
    # ── Portfolio state ──
    equity_usd: float,
    open_exposure_pct: float,
    daily_pnl_pct: float,
    available_margin_pct: float,
    open_positions: list[dict],
    # ── Market context ──
    regime: str,
    btc_dominance: Optional[float] = None,
    market_cap_change_24h_pct: Optional[float] = None,
    fear_greed_index: Optional[int] = None,
    # ── Candidates from signal engine ──
    candidates: list[dict] | None = None,
    # ── Recent trade history ──
    recent_trades: list[dict] | None = None,
) -> str:
    """
    Build the full user prompt from structured Python inputs.

    Each argument maps to a real data source in the bot:
      - equity/exposure/pnl/margin  → portfolio.py
      - open_positions              → portfolio.py
      - regime/btc_dom/fear_greed   → market_data.py + indicators.py
      - candidates                  → signal_engine.py
      - recent_trades               → logging/trade log

    Returns a single string ready to send as the user message.

    Expected dict shapes:

    open_positions item:
        {"symbol": "BTC/USDT", "side": "long", "size_usd": 2000.0,
         "entry_price": 84500.0, "current_price": 85100.0,
         "unrealized_pnl_pct": 0.71, "hold_duration_hours": 4.2,
         "stop_price": 83500.0}   # stop_price is optional

    candidates item:
        {"symbol": "ETH/USDT", "setup_type": "ema_crossover_bullish",
         "timeframe": "4h", "price": 3285.0, "signal_strength": 0.72,
         "indicators": {
             "rsi_14": 58.3, "ema_12": 3280.5, "ema_26": 3245.0,
             "atr_14": 95.2, "volume_ratio_20": 1.4,
             "funding_rate": 0.008, "macd_histogram": 12.5,
             "bollinger_position": 0.68,
             "support": 3200.0, "resistance": 3400.0,
             "open_interest_change_pct": 5.2
         }}

    recent_trades item:
        {"symbol": "SOL/USDT", "side": "long", "result": "win",
         "pnl_pct": 2.1, "hold_hours": 6.5,
         "closed_at": "2026-04-12T12:00:00Z"}
    """
    candidates = candidates or []
    recent_trades = recent_trades or []

    lines: list[str] = []
    lines.append(f"Cycle: {cycle_id}")
    lines.append("")

    # ── Portfolio ──
    lines.append("## Portfolio")
    lines.append(f"- Equity: ${equity_usd:,.2f}")
    lines.append(f"- Open exposure: {open_exposure_pct:.1f}%")
    lines.append(f"- Daily PnL: {daily_pnl_pct:+.2f}%")
    lines.append(f"- Available margin: {available_margin_pct:.1f}%")
    lines.append("")

    # ── Open Positions ──
    lines.append("## Open Positions")
    if open_positions:
        for p in open_positions:
            stop_str = ""
            if p.get("stop_price") is not None:
                stop_str = f" | stop: ${p['stop_price']:,.2f}"
            lines.append(
                f"- {p['symbol']} {p['side'].upper()} ${p['size_usd']:,.0f} | "
                f"entry: ${p['entry_price']:,.2f} | now: ${p['current_price']:,.2f} | "
                f"PnL: {p['unrealized_pnl_pct']:+.2f}% | "
                f"{p['hold_duration_hours']:.1f}h{stop_str}"
            )
    else:
        lines.append("No open positions.")
    lines.append("")

    # ── Market Context ──
    lines.append("## Market Context")
    lines.append(f"- Regime: {regime}")
    lines.append(f"- BTC dominance: {_fmt(btc_dominance, '{:.1f}%')}")
    lines.append(f"- 24h market cap change: {_fmt(market_cap_change_24h_pct, '{:+.1f}%')}")
    lines.append(f"- Fear & Greed: {_fmt(fear_greed_index)}")
    lines.append("")

    # ── Candidate Setups ──
    lines.append("## Candidate Setups")
    if candidates:
        for c in candidates:
            lines.append(
                f"- {c['symbol']} | {c['setup_type']} | {c['timeframe']} | "
                f"${c['price']:,.2f} | strength: {c['signal_strength']:.2f}"
            )
            ind = c.get("indicators", {})
            details = _format_indicators(ind)
            if details:
                lines.append(f"  Indicators: {details}")
    else:
        lines.append("No candidates this cycle.")
    lines.append("")

    # ── Recent Trades ──
    lines.append("## Recent Trades (last 10)")
    if recent_trades:
        for t in recent_trades[:10]:
            lines.append(
                f"- {t['symbol']} {t['side']} -> {t['result']} | "
                f"{t['pnl_pct']:+.2f}% | {t['hold_hours']:.1f}h | {t['closed_at']}"
            )
    else:
        lines.append("No recent trades.")
    lines.append("")

    lines.append("Return your JSON assessment now.")

    return "\n".join(lines)


def _fmt(value: Any, template: str = "{}") -> str:
    """Format a value or return 'N/A' if None."""
    if value is None:
        return "N/A"
    return template.format(value)


def _format_indicators(ind: dict) -> str:
    """Turn an indicators dict into a compact one-line summary."""
    parts: list[str] = []

    # Trend
    if ind.get("ema_12") is not None and ind.get("ema_26") is not None:
        parts.append(f"EMA12: {ind['ema_12']:.2f} / EMA26: {ind['ema_26']:.2f}")

    # Momentum
    if ind.get("rsi_14") is not None:
        parts.append(f"RSI: {ind['rsi_14']:.1f}")
    if ind.get("macd_histogram") is not None:
        parts.append(f"MACD-H: {ind['macd_histogram']:.4f}")

    # Volatility
    if ind.get("atr_14") is not None:
        parts.append(f"ATR: {ind['atr_14']:.2f}")
    if ind.get("bollinger_position") is not None:
        parts.append(f"BBPos: {ind['bollinger_position']:.2f}")

    # Volume
    if ind.get("volume_ratio_20") is not None:
        parts.append(f"VolRatio: {ind['volume_ratio_20']:.2f}")

    # Funding / OI
    if ind.get("funding_rate") is not None:
        parts.append(f"Funding: {ind['funding_rate']:.4f}")
    if ind.get("open_interest_change_pct") is not None:
        parts.append(f"OI-Chg: {ind['open_interest_change_pct']:+.1f}%")

    # Support / Resistance
    if ind.get("support") is not None:
        parts.append(f"S: ${ind['support']:,.2f}")
    if ind.get("resistance") is not None:
        parts.append(f"R: ${ind['resistance']:,.2f}")

    return " | ".join(parts)


# ═════════════════════════════════════════════════════════════════════════════
# 2. CALL CLAUDE — sends the prompt with retries and exponential backoff
# ═════════════════════════════════════════════════════════════════════════════

# Module-level stats — survives across calls within a single process
_stats = {
    "total_calls": 0,
    "total_failures": 0,
    "total_fallbacks": 0,
    "last_duration_s": 0.0,
    "last_input_tokens": 0,
    "last_output_tokens": 0,
}

# Cooldown state — skip Claude if it fails repeatedly
_consecutive_failures: int = 0
_cooldown_until: float = 0.0  # timestamp when cooldown expires


def get_stats() -> dict:
    """Return a copy of call statistics for the HUD / logging."""
    return dict(_stats)


def _is_in_cooldown() -> bool:
    """Check if Claude is in cooldown after repeated failures."""
    if _cooldown_until <= 0:
        return False
    remaining = _cooldown_until - time.time()
    if remaining > 0:
        return True
    return False


def _record_failure():
    """Track consecutive failures and trigger cooldown if threshold hit."""
    global _consecutive_failures, _cooldown_until
    _consecutive_failures += 1
    _stats["total_failures"] += 1
    if _consecutive_failures >= COOLDOWN_THRESHOLD:
        _cooldown_until = time.time() + COOLDOWN_DURATION_S
        logger.warning(
            "Claude cooldown activated — %d consecutive failures. "
            "Skipping Claude for %ds.",
            _consecutive_failures, int(COOLDOWN_DURATION_S),
        )


def _record_success():
    """Reset failure counter on a successful call."""
    global _consecutive_failures, _cooldown_until
    _consecutive_failures = 0
    _cooldown_until = 0


def call_claude(user_prompt: str) -> Optional[str]:
    """
    Call the Claude API and return raw response text.

    Retries with escalating delays [1, 2, 5, 10]s.
    Returns None if all attempts fail or if in cooldown.
    """
    global _consecutive_failures

    api_key = _get_api_key()
    model = _get_model()
    temperature = _get_temperature()

    if not api_key:
        logger.error(
            "ANTHROPIC_API_KEY not set — cannot call Claude. "
            "Set it in .env or as an environment variable."
        )
        return None

    # Skip if in cooldown
    if _is_in_cooldown():
        remaining = _cooldown_until - time.time()
        logger.warning(
            "Claude cooldown active — %.0fs remaining (%d consecutive failures). Using fallback.",
            remaining, _consecutive_failures,
        )
        return None

    client = anthropic.Anthropic(api_key=api_key)
    last_error: Optional[Exception] = None
    max_attempts = len(RETRY_DELAYS) + 1  # initial try + retries

    for attempt in range(1, max_attempts + 1):
        _stats["total_calls"] += 1
        start = time.monotonic()

        try:
            logger.info(
                "Claude call attempt %d/%d | model=%s | temp=%.1f",
                attempt, max_attempts, model, temperature,
            )

            message = client.messages.create(
                model=model,
                max_tokens=MAX_TOKENS,
                temperature=temperature,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )

            duration = time.monotonic() - start
            _stats["last_duration_s"] = round(duration, 2)
            _stats["last_input_tokens"] = message.usage.input_tokens
            _stats["last_output_tokens"] = message.usage.output_tokens

            raw = message.content[0].text

            logger.info(
                "Claude responded in %.2fs | in=%d tok | out=%d tok",
                duration, message.usage.input_tokens, message.usage.output_tokens,
            )
            _record_success()
            return raw

        except anthropic.RateLimitError as e:
            last_error = e
            delay = RETRY_DELAYS[min(attempt - 1, len(RETRY_DELAYS) - 1)]
            logger.warning("Rate limited (attempt %d). Retrying in %.0fs...", attempt, delay)
            time.sleep(delay)

        except anthropic.APIStatusError as e:
            last_error = e
            if e.status_code == 401:
                logger.error(
                    "Claude API: INVALID API KEY (401). "
                    "Check ANTHROPIC_API_KEY in your .env file. Key starts with: %s...",
                    api_key[:8] if len(api_key) > 8 else "???"
                )
                _record_failure()
                return None
            elif e.status_code == 400:
                logger.error("Claude API: BAD REQUEST (400) — %s", e.message)
                _record_failure()
                return None
            elif e.status_code in (500, 502, 503, 529):
                delay = RETRY_DELAYS[min(attempt - 1, len(RETRY_DELAYS) - 1)]
                logger.warning(
                    "Claude API error %d (attempt %d). Retrying in %.0fs...",
                    e.status_code, attempt, delay,
                )
                time.sleep(delay)
            else:
                logger.error("Claude API error %d (non-retryable): %s", e.status_code, e)
                _record_failure()
                return None

        except anthropic.APITimeoutError as e:
            last_error = e
            delay = RETRY_DELAYS[min(attempt - 1, len(RETRY_DELAYS) - 1)]
            logger.warning("Claude timeout (attempt %d). Retrying in %.0fs...", attempt, delay)
            time.sleep(delay)

        except anthropic.APIConnectionError as e:
            last_error = e
            delay = RETRY_DELAYS[min(attempt - 1, len(RETRY_DELAYS) - 1)]
            logger.warning("Connection error (attempt %d). Retrying in %.0fs...", attempt, delay)
            time.sleep(delay)

    # All retries exhausted
    logger.error("All %d Claude attempts failed. Last error: %s", max_attempts, last_error)
    _record_failure()
    return None


# ═════════════════════════════════════════════════════════════════════════════
# 3. PARSE RESPONSE — validate raw text into a typed decision dict
# ═════════════════════════════════════════════════════════════════════════════

def parse_response(raw_text: str, cycle_id: str) -> Optional[dict]:
    """
    Parse Claude's raw output into a validated decision dictionary.

    Performs three layers of validation:
      1. JSON syntax — can we parse it at all?
      2. Schema validation — does it match ClaudeResponse fields/types/ranges?
      3. Semantic checks — do entry/stop/target make directional sense?

    Returns a plain dict ready for the rest of the bot, or None if
    validation fails at any layer.
    """
    # ── Strip markdown fences (Claude sometimes wraps despite instructions) ──
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        try:
            first_nl = cleaned.index("\n")
            cleaned = cleaned[first_nl + 1:]
        except ValueError:
            pass
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # ── Layer 1: JSON parse ──
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.error(
            "JSON parse failed: %s | raw (first 300 chars): %.300s",
            e, raw_text,
        )
        return None

    if not isinstance(data, dict):
        logger.error("Claude returned JSON but not an object (got %s)", type(data).__name__)
        return None

    # ── Layer 2: Pydantic schema validation ──
    try:
        response = ClaudeResponse.model_validate(data)
    except ValidationError as e:
        logger.error(
            "Schema validation failed:\n%s\nRaw data keys: %s",
            e, list(data.keys()),
        )
        return None

    # ── Layer 3: Semantic checks (warnings, not blockers) ──
    trade_warnings = response.validate_trade_completeness()
    price_warnings = response.validate_price_logic()

    for w in trade_warnings:
        logger.warning("Trade completeness: %s", w)
    for w in price_warnings:
        logger.warning("Price logic: %s", w)

    # ── Convert to plain dict for downstream consumption ──
    decision = response.model_dump()

    # Attach metadata the rest of the bot can use
    decision["_valid"] = True
    decision["_warnings"] = trade_warnings + price_warnings
    decision["_is_trade"] = response.is_trade()
    decision["_is_wait"] = response.is_wait()

    logger.info(
        "Parsed decision: action=%s symbol=%s confidence=%d warnings=%d",
        decision["action"], decision["top_symbol"], decision["confidence"],
        len(decision["_warnings"]),
    )
    return decision


# ═════════════════════════════════════════════════════════════════════════════
# 4. SAFE HOLD — fallback when Claude fails or returns garbage
# ═════════════════════════════════════════════════════════════════════════════

def safe_hold(cycle_id: str, reason: str = "Claude unavailable or returned invalid data") -> dict:
    """
    Generate a safe HOLD / NO-TRADE decision.

    Called when:
      - Claude API is unreachable
      - Response is not valid JSON
      - Response fails schema validation
      - Any unexpected error in the brain pipeline

    The returned dict has the same shape as a successful parse_response()
    output, so downstream code doesn't need to branch on the source.
    """
    now = datetime.now(timezone.utc).isoformat()

    decision = {
        "timestamp": now,
        "cycle_id": cycle_id,
        "market_regime": "unknown",
        "summary": f"Brain fallback: {reason}",
        "top_symbol": None,
        "action": Action.HOLD.value,
        "direction": Direction.NEUTRAL.value,
        "confidence": 1,
        "setup_name": None,
        "thesis": None,
        "invalidation_reason": None,
        "entry_idea": None,
        "stop_idea": None,
        "target_idea": None,
        "risk_flags": ["claude_brain_fallback"],
        "wait_reason": reason,
        "ranking_of_candidates": [],
        "notes_for_hud": "Brain offline — holding position, no new trades.",
        # Metadata
        "_valid": False,
        "_warnings": [reason],
        "_is_trade": False,
        "_is_wait": True,
    }

    logger.warning("Safe hold triggered: %s", reason)
    return decision


# ═════════════════════════════════════════════════════════════════════════════
# 5. FALLBACK DECISION — deterministic strategy when Claude is unavailable
# ═════════════════════════════════════════════════════════════════════════════

def fallback_decision(
    cycle_id: str,
    regime: str,
    candidates: list[dict] | None = None,
) -> dict:
    """
    Deterministic fallback when Claude is down. Uses signal engine candidates
    and regime to make a simple trend-following decision.

    Rules:
      - Only acts on the top candidate (highest signal_strength)
      - Only buys in trending_up regime (no shorts in fallback — too risky)
      - Requires signal_strength >= 0.6
      - Uses candidate's indicators for entry/stop/target
      - Returns same dict shape as parse_response() so downstream is unchanged

    This is intentionally conservative. It exists so the bot doesn't sit
    idle for 60s+ during Claude outages, not to replace Claude's analysis.
    """
    now = datetime.now(timezone.utc).isoformat()
    candidates = candidates or []

    # Filter to strong candidates in a favorable regime
    if regime not in ("trending_up",) or not candidates:
        _stats["total_fallbacks"] += 1
        logger.info("Fallback: no action (regime=%s, candidates=%d)", regime, len(candidates))
        return {
            "timestamp": now,
            "cycle_id": cycle_id,
            "market_regime": regime,
            "summary": f"Fallback: regime {regime} — not favorable for deterministic entry.",
            "top_symbol": None,
            "action": Action.HOLD.value,
            "direction": Direction.NEUTRAL.value,
            "confidence": 1,
            "setup_name": None,
            "thesis": None,
            "invalidation_reason": None,
            "entry_idea": None,
            "stop_idea": None,
            "target_idea": None,
            "risk_flags": ["fallback_mode"],
            "wait_reason": f"Fallback mode — regime '{regime}' not suitable for auto-entry.",
            "ranking_of_candidates": [],
            "notes_for_hud": "Claude offline. Fallback holding — no favorable regime.",
            "_valid": False,
            "_warnings": ["fallback_mode"],
            "_is_trade": False,
            "_is_wait": True,
            "_source": "fallback",
        }

    # Pick the strongest candidate
    top = max(candidates, key=lambda c: c.get("signal_strength", 0))

    if top.get("signal_strength", 0) < 0.6:
        _stats["total_fallbacks"] += 1
        logger.info("Fallback: no action — top candidate strength %.2f < 0.6", top["signal_strength"])
        return {
            "timestamp": now, "cycle_id": cycle_id, "market_regime": regime,
            "summary": "Fallback: strongest candidate below threshold.",
            "top_symbol": None, "action": Action.HOLD.value,
            "direction": Direction.NEUTRAL.value, "confidence": 1,
            "setup_name": None, "thesis": None, "invalidation_reason": None,
            "entry_idea": None, "stop_idea": None, "target_idea": None,
            "risk_flags": ["fallback_mode"], "ranking_of_candidates": [],
            "wait_reason": f"Fallback: top signal {top['signal_strength']:.2f} below 0.6 threshold.",
            "notes_for_hud": "Claude offline. Fallback: signal too weak.",
            "_valid": False, "_warnings": ["fallback_mode"],
            "_is_trade": False, "_is_wait": True, "_source": "fallback",
        }

    # Build a BUY decision from the top candidate
    sym = top["symbol"]
    price = top["price"]
    ind = top.get("indicators", {})
    atr = ind.get("atr_14", price * 0.015)  # fallback 1.5% if no ATR

    # Stop at 1.5x ATR below entry, target at 3x ATR above
    stop = round(price - 1.5 * atr, 2)
    target = round(price + 3.0 * atr, 2)
    strength = top.get("signal_strength", 0.6)
    confidence = min(6, max(5, int(strength * 8)))  # map 0.6-1.0 → 5-6

    _stats["total_fallbacks"] += 1
    logger.info(
        "Fallback decision: BUY %s @ $%.2f | stop=$%.2f | TP=$%.2f | conf=%d | strength=%.2f",
        sym, price, stop, target, confidence, strength,
    )

    return {
        "timestamp": now,
        "cycle_id": cycle_id,
        "market_regime": regime,
        "summary": f"Fallback: auto-entry on {sym} — {top['setup_type']} with strength {strength:.2f}.",
        "top_symbol": sym,
        "action": Action.BUY.value,
        "direction": Direction.LONG.value,
        "confidence": confidence,
        "setup_name": f"fallback_{top.get('setup_type', 'trend')}",
        "thesis": f"Deterministic fallback: {top['setup_type']} on {sym}, "
                  f"strength {strength:.2f}, regime {regime}. Claude unavailable.",
        "invalidation_reason": f"Price below ${stop:.2f} (1.5x ATR)",
        "entry_idea": price,
        "stop_idea": stop,
        "target_idea": target,
        "risk_flags": ["fallback_mode", "no_claude_analysis"],
        "wait_reason": None,
        "ranking_of_candidates": [
            {"symbol": c["symbol"], "rank": i + 1,
             "score": round(c.get("signal_strength", 0) * 10, 1),
             "reason": c.get("setup_type", "unknown")}
            for i, c in enumerate(sorted(candidates, key=lambda x: -x.get("signal_strength", 0)))
        ],
        "notes_for_hud": f"Claude offline — fallback BUY {sym} (strength {strength:.2f})",
        "_valid": False,  # False because not from Claude
        "_warnings": ["fallback_mode"],
        "_is_trade": True,
        "_is_wait": False,
        "_source": "fallback",
    }


# ═════════════════════════════════════════════════════════════════════════════
# 6. ORCHESTRATOR — ties the functions together for one cycle
# ═════════════════════════════════════════════════════════════════════════════

def run_cycle(
    cycle_id: str,
    # ── Portfolio ──
    equity_usd: float,
    open_exposure_pct: float,
    daily_pnl_pct: float,
    available_margin_pct: float,
    open_positions: list[dict],
    # ── Market ──
    regime: str,
    btc_dominance: Optional[float] = None,
    market_cap_change_24h_pct: Optional[float] = None,
    fear_greed_index: Optional[int] = None,
    # ── Candidates ──
    candidates: list[dict] | None = None,
    # ── History ──
    recent_trades: list[dict] | None = None,
) -> dict:
    """
    Run one full brain cycle: build → call → parse → fallback.

    Always returns a valid decision dict. Never raises.
    Priority: Claude response > fallback decision > safe hold.
    """
    candidates = candidates or []

    # Step 1: Build the prompt
    try:
        prompt = build_prompt(
            cycle_id=cycle_id,
            equity_usd=equity_usd,
            open_exposure_pct=open_exposure_pct,
            daily_pnl_pct=daily_pnl_pct,
            available_margin_pct=available_margin_pct,
            open_positions=open_positions,
            regime=regime,
            btc_dominance=btc_dominance,
            market_cap_change_24h_pct=market_cap_change_24h_pct,
            fear_greed_index=fear_greed_index,
            candidates=candidates,
            recent_trades=recent_trades,
        )
    except Exception as e:
        logger.error("Failed to build prompt: %s", e, exc_info=True)
        return safe_hold(cycle_id, reason=f"Prompt build failed: {e}")

    # Step 2: Call Claude
    raw_text = call_claude(prompt)

    if raw_text is not None:
        # Step 3: Parse and validate
        decision = parse_response(raw_text, cycle_id)
        if decision is not None:
            decision["_source"] = "claude"
            return decision
        # Parse failed — fall through to fallback
        logger.warning("Claude returned unparseable response — trying fallback")

    # Step 4: Claude failed or returned garbage — use deterministic fallback
    logger.warning("Claude failed — using fallback decision system")
    return fallback_decision(cycle_id, regime, candidates)


# ═════════════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Standalone test. Run with:
        export ANTHROPIC_API_KEY=sk-ant-...
        python -m core.claude_brain

    Uses fake market data to demonstrate the full cycle.
    Replace each section with real data from your modules:
        - portfolio state     → from portfolio.py
        - regime/indicators   → from market_data.py + indicators.py
        - candidates          → from signal_engine.py
        - recent_trades       → from your trade log (data/trades.jsonl)
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    from datetime import datetime, timezone

    cycle_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # ── PLUG IN: portfolio.py would provide these ──
    equity_usd = 10_000.00
    open_exposure_pct = 27.5
    daily_pnl_pct = 1.2
    available_margin_pct = 72.5
    open_positions = [
        {
            "symbol": "BTC/USDT",
            "side": "long",
            "size_usd": 2750.00,
            "entry_price": 84_500.00,
            "current_price": 85_100.00,
            "unrealized_pnl_pct": 0.71,
            "hold_duration_hours": 4.2,
            "stop_price": 83_000.00,
        },
    ]

    # ── PLUG IN: market_data.py + indicators.py would provide these ──
    regime = "trending_up"
    btc_dominance = 54.2
    market_cap_change_24h_pct = 2.1
    fear_greed_index = 68

    # ── PLUG IN: signal_engine.py would provide these ──
    candidates = [
        {
            "symbol": "ETH/USDT",
            "setup_type": "ema_crossover_bullish",
            "timeframe": "4h",
            "price": 3285.00,
            "signal_strength": 0.72,
            "indicators": {
                "rsi_14": 58.3,
                "ema_12": 3280.50,
                "ema_26": 3245.00,
                "atr_14": 95.20,
                "volume_ratio_20": 1.4,
                "funding_rate": 0.008,
                "macd_histogram": 12.50,
                "bollinger_position": 0.68,
                "support": 3200.00,
                "resistance": 3400.00,
                "open_interest_change_pct": 5.2,
            },
        },
        {
            "symbol": "SOL/USDT",
            "setup_type": "volume_breakout",
            "timeframe": "1h",
            "price": 178.50,
            "signal_strength": 0.55,
            "indicators": {
                "rsi_14": 62.1,
                "ema_12": 177.80,
                "ema_26": 175.20,
                "atr_14": 4.30,
                "volume_ratio_20": 1.8,
                "funding_rate": 0.012,
                "support": 172.00,
                "resistance": 185.00,
            },
        },
    ]

    # ── PLUG IN: data/trades.jsonl would provide these ──
    recent_trades = [
        {
            "symbol": "SOL/USDT",
            "side": "long",
            "result": "win",
            "pnl_pct": 2.1,
            "hold_hours": 6.5,
            "closed_at": "2026-04-12T12:00:00Z",
        },
        {
            "symbol": "AVAX/USDT",
            "side": "long",
            "result": "loss",
            "pnl_pct": -1.3,
            "hold_hours": 3.2,
            "closed_at": "2026-04-12T08:30:00Z",
        },
    ]

    # ── RUN ──
    decision = run_cycle(
        cycle_id=cycle_id,
        equity_usd=equity_usd,
        open_exposure_pct=open_exposure_pct,
        daily_pnl_pct=daily_pnl_pct,
        available_margin_pct=available_margin_pct,
        open_positions=open_positions,
        regime=regime,
        btc_dominance=btc_dominance,
        market_cap_change_24h_pct=market_cap_change_24h_pct,
        fear_greed_index=fear_greed_index,
        candidates=candidates,
        recent_trades=recent_trades,
    )

    print("\n" + "=" * 60)
    print("SAURON BRAIN — DECISION")
    print("=" * 60)
    print(json.dumps(decision, indent=2, default=str))
    print(f"\nValid: {decision['_valid']}")
    print(f"Trade: {decision['_is_trade']}")
    print(f"Action: {decision['action']}")
    print(f"Stats: {get_stats()}")
