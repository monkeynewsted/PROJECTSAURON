"""
Sauron — Example Claude Responses

Two canonical examples used for:
  - Testing the Pydantic schema
  - Documenting what "good output" looks like
  - Potential few-shot injection into prompts if Claude drifts

Run this file directly to validate both examples:
    python -m schemas.examples
"""

from schemas.claude_response import ClaudeResponse

# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 1: TRADE DECISION
# ══════════════════════════════════════════════════════════════════════════════

EXAMPLE_TRADE = {
    "timestamp": "2026-04-12T18:30:00Z",
    "cycle_id": "2026-04-12T18:30:00Z",
    "market_regime": "trending_up",
    "summary": "BTC broke above 86k on strong volume with altcoins rotating in. Funding rates mildly positive but not overheated. Breadth improving across large caps.",
    "top_symbol": "ETH/USDT",
    "action": "buy",
    "direction": "long",
    "confidence": 7,
    "setup_name": "EMA crossover + volume confirmation",
    "thesis": "ETH 4h EMA12 crossed above EMA26 with volume at 1.4x 20-period average. RSI 58 has room to run. ETH historically lags BTC rallies by 12-24h — this looks like early rotation into the second-largest cap.",
    "invalidation_reason": "ETH fails to hold above 3250 (prior EMA26 level) or BTC rejects hard at 87k, dragging the market.",
    "entry_idea": 3285.00,
    "stop_idea": 3200.00,
    "target_idea": 3480.00,
    "risk_flags": [
        "BTC approaching weekly resistance at 87k",
        "Funding rates creeping positive across majors",
        "Weekend liquidity — wider spreads after Friday close"
    ],
    "wait_reason": None,
    "ranking_of_candidates": [
        {
            "symbol": "ETH/USDT",
            "rank": 1,
            "score": 7.2,
            "reason": "Strongest crossover signal with volume confirmation and room in RSI"
        },
        {
            "symbol": "SOL/USDT",
            "rank": 2,
            "score": 5.8,
            "reason": "Breakout forming but volume lagging — needs confirmation"
        },
        {
            "symbol": "AVAX/USDT",
            "rank": 3,
            "score": 3.1,
            "reason": "RSI oversold bounce possible but trend still down on daily"
        }
    ],
    "notes_for_hud": "Eye on ETH — crossover confirmed, riding the BTC wave."
}


# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 2: NO-TRADE DECISION
# ══════════════════════════════════════════════════════════════════════════════

EXAMPLE_NO_TRADE = {
    "timestamp": "2026-04-12T22:00:00Z",
    "cycle_id": "2026-04-12T22:00:00Z",
    "market_regime": "ranging",
    "summary": "BTC stuck between 84.5k-86k for 18 hours. Volume declining. No altcoin showing independent strength. Classic weekend range compression — breakout likely Monday.",
    "top_symbol": None,
    "action": "hold",
    "direction": "neutral",
    "confidence": 3,
    "setup_name": None,
    "thesis": None,
    "invalidation_reason": None,
    "entry_idea": None,
    "stop_idea": None,
    "target_idea": None,
    "risk_flags": [
        "Weekend low liquidity increases slippage risk",
        "BTC range getting tighter — violent breakout possible either direction"
    ],
    "wait_reason": "No clear edge. All candidates are mid-range with weak volume. Sitting in compressed range is a coin flip — wait for the Monday breakout to establish direction.",
    "ranking_of_candidates": [
        {
            "symbol": "ETH/USDT",
            "rank": 1,
            "score": 3.5,
            "reason": "Best of a weak batch — still ranging, no trigger"
        },
        {
            "symbol": "SOL/USDT",
            "rank": 2,
            "score": 2.8,
            "reason": "Attempted breakout failed, now back in range"
        },
        {
            "symbol": "AVAX/USDT",
            "rank": 3,
            "score": 1.9,
            "reason": "Downtrend intact, no reversal signal"
        }
    ],
    "notes_for_hud": "The Eye watches. No worthy prey — patience."
}


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_examples():
    """Parse both examples through the Pydantic schema to confirm they're valid."""
    print("Validating trade example...")
    trade = ClaudeResponse.model_validate(EXAMPLE_TRADE)
    assert trade.is_trade()
    assert not trade.is_wait()
    warnings = trade.validate_trade_completeness()
    price_warnings = trade.validate_price_logic()
    print(f"  ✓ Valid. Trade warnings: {warnings}. Price warnings: {price_warnings}")

    print("Validating no-trade example...")
    no_trade = ClaudeResponse.model_validate(EXAMPLE_NO_TRADE)
    assert not no_trade.is_trade()
    assert no_trade.is_wait()
    warnings = no_trade.validate_trade_completeness()
    print(f"  ✓ Valid. Warnings: {warnings}")

    print("\nBoth examples pass schema validation.")


if __name__ == "__main__":
    validate_examples()
