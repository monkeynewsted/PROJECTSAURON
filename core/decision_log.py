"""
Sauron — Decision Logger
core/decision_log.py

Structured JSONL logging of every pipeline cycle. Every decision —
accepted, rejected, or fallback — gets a full record. Append-only,
greppable, no database required.

Three log files:
  data/decisions.jsonl  — every cycle's full decision record
  data/trades.jsonl     — only executed trades
  data/errors.jsonl     — brain failures, validation errors
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger("sauron.log")

DATA_DIR = Path("data")


def _ensure_data_dir():
    DATA_DIR.mkdir(exist_ok=True)


def _append_jsonl(filepath: Path, record: dict):
    _ensure_data_dir()
    with open(filepath, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def log_cycle(
    cycle_id: str,
    regime: str,
    candidates_count: int,
    decision: dict,
    risk_verdict: Optional[dict],
    execution_result: Optional[dict],
    brain_stats: Optional[dict] = None,
    duration_s: float = 0.0,
):
    """
    Log a complete pipeline cycle.

    Called once at the end of every cycle, regardless of outcome.
    This is the primary audit trail.
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cycle_id": cycle_id,
        "regime": regime,
        "candidates_count": candidates_count,
        "decision": {
            "action": decision.get("action"),
            "symbol": decision.get("top_symbol"),
            "confidence": decision.get("confidence"),
            "direction": decision.get("direction"),
            "thesis": decision.get("thesis"),
            "wait_reason": decision.get("wait_reason"),
            "valid": decision.get("_valid", False),
        },
        "risk_verdict": risk_verdict,
        "execution": execution_result,
        "brain_stats": brain_stats,
        "cycle_duration_s": round(duration_s, 2),
    }

    _append_jsonl(DATA_DIR / "decisions.jsonl", record)

    # Also log to Python logger for terminal output
    action = decision.get("action", "?")
    symbol = decision.get("top_symbol", "—")
    conf = decision.get("confidence", 0)

    if execution_result and execution_result.get("executed"):
        outcome = "EXECUTED"
    elif risk_verdict and not risk_verdict.get("approved"):
        outcome = "REJECTED"
    else:
        outcome = "NO_TRADE"

    logger.info(
        "Cycle %s | %s | %s %s conf=%d | %.1fs",
        cycle_id[-8:], outcome, action.upper(), symbol, conf, duration_s,
    )


def log_trade(trade_record: dict):
    """Log an executed trade (open or close) to trades.jsonl."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **trade_record,
    }
    _append_jsonl(DATA_DIR / "trades.jsonl", record)


def log_error(cycle_id: str, error_type: str, details: str):
    """Log a brain failure or validation error."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cycle_id": cycle_id,
        "error_type": error_type,
        "details": details,
    }
    _append_jsonl(DATA_DIR / "errors.jsonl", record)
    logger.error("Cycle %s | %s: %s", cycle_id[-8:], error_type, details)


# ═════════════════════════════════════════════════════════════════
# Sample log output formatters (for terminal display)
# ═════════════════════════════════════════════════════════════════

def format_accepted(decision: dict, verdict_dict: dict, exec_result: dict) -> str:
    """Format an accepted decision for terminal display."""
    lines = [
        f"  ✓ APPROVED — {decision['action'].upper()} {decision.get('top_symbol', '?')}",
        f"    Confidence: {decision.get('confidence', '?')}/10",
        f"    Thesis: {decision.get('thesis', 'N/A')}",
        f"    Size: ${verdict_dict.get('position_size_usd', 0):,.0f}",
        f"    Entry: ${decision.get('entry_idea', 0):,.2f} → Target: ${decision.get('target_idea', 0):,.2f}",
        f"    Stop: ${verdict_dict.get('stop_price', 0):,.2f}",
    ]
    return "\n".join(lines)


def format_rejected(decision: dict, verdict_dict: dict) -> str:
    """Format a rejected decision for terminal display."""
    reasons = verdict_dict.get("reject_reasons", [])
    lines = [
        f"  ✗ REJECTED — {decision['action'].upper()} {decision.get('top_symbol', '?')}",
        f"    Confidence: {decision.get('confidence', '?')}/10",
    ]
    for r in reasons:
        lines.append(f"    → {r}")
    return "\n".join(lines)


def format_no_trade(decision: dict) -> str:
    """Format a no-trade decision for terminal display."""
    return (
        f"  — NO TRADE — {decision.get('action', '?').upper()}\n"
        f"    Reason: {decision.get('wait_reason', 'N/A')}"
    )
