"""
Sauron — Paper Trading Analyzer
analyzer.py

Reads JSONL log files produced by the pipeline and computes
paper-trading performance metrics.

Reads:
  data/decisions.jsonl  — every cycle (action, regime, confidence, verdict)
  data/trades.jsonl     — executed trades (open/close, PnL)

Outputs:
  - Terminal summary
  - data/analysis.json  — machine-readable summary

Run:
    python analyzer.py

Limitations:
  - Equity curve / max drawdown requires trade-level PnL records.
    If no trades have closed yet, drawdown will show as N/A.
  - Setup type breakdowns rely on the 'setup_name' field in decisions.
    If Claude didn't return one, those trades appear under 'unknown'.
  - Win rate by confidence bucket uses the confidence at decision time,
    which may differ from the confidence at trade close if multiple
    cycles passed.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path


DATA_DIR = Path("data")
DECISIONS_FILE = DATA_DIR / "decisions.jsonl"
TRADES_FILE = DATA_DIR / "trades.jsonl"
OUTPUT_FILE = DATA_DIR / "analysis.json"


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file into a list of dicts. Returns [] if missing."""
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def analyze():
    decisions = load_jsonl(DECISIONS_FILE)
    trades = load_jsonl(TRADES_FILE)

    if not decisions:
        print("No decisions found in", DECISIONS_FILE)
        print("Run the pipeline first: python pipeline.py")
        return

    # ═══════════════════════════════════════════════════════
    # CYCLE STATISTICS
    # ═══════════════════════════════════════════════════════
    total_cycles = len(decisions)

    # Parse timestamps to get date range
    timestamps = []
    for d in decisions:
        ts_str = d.get("timestamp", "")
        try:
            timestamps.append(datetime.fromisoformat(ts_str))
        except (ValueError, TypeError):
            pass

    if timestamps:
        first_ts = min(timestamps)
        last_ts = max(timestamps)
        span_hours = (last_ts - first_ts).total_seconds() / 3600
        span_days = max(span_hours / 24, 1 / 24)  # at least 1 minute
    else:
        first_ts = last_ts = None
        span_hours = 0
        span_days = 1

    # Count actions
    action_counts = defaultdict(int)
    for d in decisions:
        action = d.get("decision", {}).get("action", "unknown")
        action_counts[action] += 1

    # Count by regime
    regime_counts = defaultdict(int)
    for d in decisions:
        regime_counts[d.get("regime", "unknown")] += 1

    # Count executed vs rejected vs no-trade
    executed_count = 0
    rejected_count = 0
    no_trade_count = 0
    for d in decisions:
        ex = d.get("execution")
        rv = d.get("risk_verdict")
        if ex and ex.get("executed"):
            executed_count += 1
        elif rv and not rv.get("approved", True):
            rejected_count += 1
        else:
            no_trade_count += 1

    # Brain valid vs fallback
    brain_valid = sum(1 for d in decisions if d.get("decision", {}).get("valid"))
    brain_fallback = total_cycles - brain_valid

    # ═══════════════════════════════════════════════════════
    # TRADE STATISTICS (from trades.jsonl)
    # ═══════════════════════════════════════════════════════

    # Separate opens and closes
    # Trade records from execution.py have different shapes:
    #   opens:  {"executed": true, "symbol", "side", "size_usd", "entry_price", ...}
    #   closes: {"executed": true, "symbol", "result", "pnl_pct", "reason", ...}
    # Stop hits also produce close records.
    closed_trades = [t for t in trades if "pnl_pct" in t and "result" in t]
    opened_trades = [t for t in trades if "entry_price" in t and "pnl_pct" not in t]

    total_closed = len(closed_trades)
    total_opened = len(opened_trades)

    if total_closed > 0:
        wins = [t for t in closed_trades if t.get("result") == "win"]
        losses = [t for t in closed_trades if t.get("result") == "loss"]
        breakevens = [t for t in closed_trades if t.get("result") == "breakeven"]

        win_count = len(wins)
        loss_count = len(losses)
        win_rate = win_count / total_closed

        win_pnls = [t["pnl_pct"] for t in wins]
        loss_pnls = [t["pnl_pct"] for t in losses]
        all_pnls = [t["pnl_pct"] for t in closed_trades]

        avg_win = sum(win_pnls) / len(win_pnls) if win_pnls else 0
        avg_loss = sum(loss_pnls) / len(loss_pnls) if loss_pnls else 0
        avg_pnl = sum(all_pnls) / len(all_pnls)

        # Expectancy = (win_rate * avg_win) + (loss_rate * avg_loss)
        # avg_loss is negative, so this naturally subtracts
        expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

        best_trade = max(all_pnls)
        worst_trade = min(all_pnls)

        # Max drawdown from cumulative PnL
        # This is approximate — we track % returns, not equity curve
        cumulative = 0
        peak = 0
        max_dd = 0
        for pnl in all_pnls:
            cumulative += pnl
            if cumulative > peak:
                peak = cumulative
            dd = peak - cumulative
            if dd > max_dd:
                max_dd = dd

        # By symbol
        by_symbol = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl_sum": 0})
        for t in closed_trades:
            sym = t.get("symbol", "unknown")
            by_symbol[sym]["trades"] += 1
            by_symbol[sym]["pnl_sum"] += t["pnl_pct"]
            if t.get("result") == "win":
                by_symbol[sym]["wins"] += 1

        # By regime (match trades to decisions by timestamp proximity)
        # Since trades.jsonl doesn't have regime, we look it up from decisions
        # by finding the decision closest in time. This is best-effort.
        by_regime = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl_sum": 0})
        for t in closed_trades:
            # Find matching decision by symbol and approximate time
            regime = _find_regime_for_trade(t, decisions)
            by_regime[regime]["trades"] += 1
            by_regime[regime]["pnl_sum"] += t["pnl_pct"]
            if t.get("result") == "win":
                by_regime[regime]["wins"] += 1

        # By confidence bucket
        by_confidence = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl_sum": 0})
        for t in closed_trades:
            conf = _find_confidence_for_trade(t, decisions)
            bucket = _confidence_bucket(conf)
            by_confidence[bucket]["trades"] += 1
            by_confidence[bucket]["pnl_sum"] += t["pnl_pct"]
            if t.get("result") == "win":
                by_confidence[bucket]["wins"] += 1

    else:
        win_count = loss_count = 0
        win_rate = avg_win = avg_loss = avg_pnl = expectancy = 0
        best_trade = worst_trade = max_dd = 0
        by_symbol = {}
        by_regime = {}
        by_confidence = {}

    # ═══════════════════════════════════════════════════════
    # DECISION-LEVEL STATS (setup types from decisions)
    # ═══════════════════════════════════════════════════════
    # Count setups seen in executed decisions (even if not yet closed)
    setup_counts = defaultdict(int)
    for d in decisions:
        ex = d.get("execution")
        if ex and ex.get("executed"):
            # Setup type comes from the decision, not the trade record
            setup = d.get("decision", {}).get("setup_name") or "unknown"
            setup_counts[setup] += 1

    # ═══════════════════════════════════════════════════════
    # OUTPUT
    # ═══════════════════════════════════════════════════════
    summary = {
        "period": {
            "first_cycle": first_ts.isoformat() if first_ts else None,
            "last_cycle": last_ts.isoformat() if last_ts else None,
            "span_hours": round(span_hours, 1),
            "span_days": round(span_days, 2),
        },
        "cycles": {
            "total": total_cycles,
            "per_day": round(total_cycles / span_days, 1),
            "executed": executed_count,
            "rejected": rejected_count,
            "no_trade": no_trade_count,
            "brain_valid": brain_valid,
            "brain_fallback": brain_fallback,
        },
        "actions": dict(action_counts),
        "trades": {
            "opened": total_opened,
            "closed": total_closed,
            "wins": win_count,
            "losses": loss_count,
            "win_rate": round(win_rate, 4),
            "avg_win_pct": round(avg_win, 2),
            "avg_loss_pct": round(avg_loss, 2),
            "avg_pnl_pct": round(avg_pnl, 2),
            "expectancy_pct": round(expectancy, 2),
            "best_trade_pct": round(best_trade, 2),
            "worst_trade_pct": round(worst_trade, 2),
            "max_drawdown_pct": round(max_dd, 2),
        },
        "by_symbol": {k: _fmt_bucket(v) for k, v in sorted(by_symbol.items())},
        "by_regime": {k: _fmt_bucket(v) for k, v in sorted(by_regime.items())},
        "by_confidence": {k: _fmt_bucket(v) for k, v in sorted(by_confidence.items())},
        "by_setup": dict(setup_counts),
        "regime_distribution": dict(regime_counts),
    }

    # Write JSON
    DATA_DIR.mkdir(exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Print terminal report
    _print_report(summary)

    return summary


# ═══════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════

def _find_regime_for_trade(trade: dict, decisions: list[dict]) -> str:
    """Best-effort: find the regime from the decision that opened this trade."""
    sym = trade.get("symbol")
    for d in reversed(decisions):
        ex = d.get("execution")
        if ex and ex.get("symbol") == sym and ex.get("executed"):
            return d.get("regime", "unknown")
    return "unknown"


def _find_confidence_for_trade(trade: dict, decisions: list[dict]) -> int:
    """Best-effort: find the confidence from the decision that opened this trade."""
    sym = trade.get("symbol")
    for d in reversed(decisions):
        ex = d.get("execution")
        if ex and ex.get("symbol") == sym and ex.get("executed"):
            return d.get("decision", {}).get("confidence", 0)
    return 0


def _confidence_bucket(conf: int) -> str:
    if conf <= 3:
        return "low (1-3)"
    if conf <= 6:
        return "mid (4-6)"
    if conf <= 8:
        return "high (7-8)"
    return "extreme (9-10)"


def _fmt_bucket(bucket: dict) -> dict:
    trades = bucket["trades"]
    return {
        "trades": trades,
        "wins": bucket["wins"],
        "win_rate": round(bucket["wins"] / trades, 2) if trades > 0 else 0,
        "total_pnl_pct": round(bucket["pnl_sum"], 2),
        "avg_pnl_pct": round(bucket["pnl_sum"] / trades, 2) if trades > 0 else 0,
    }


def _print_report(s: dict):
    """Print a formatted terminal report."""
    print()
    print("=" * 60)
    print("  SAURON — PAPER TRADING ANALYSIS")
    print("=" * 60)

    p = s["period"]
    print(f"\n  Period: {p['first_cycle'] or 'N/A'}")
    print(f"      to: {p['last_cycle'] or 'N/A'}")
    print(f"    Span: {p['span_hours']}h ({p['span_days']} days)")

    c = s["cycles"]
    print(f"\n  ── Cycles ───────────────────────────────")
    print(f"  Total:      {c['total']}")
    print(f"  Per day:    {c['per_day']}")
    print(f"  Executed:   {c['executed']}")
    print(f"  Rejected:   {c['rejected']}")
    print(f"  No trade:   {c['no_trade']}")
    print(f"  Brain OK:   {c['brain_valid']}  |  Fallback: {c['brain_fallback']}")

    print(f"\n  ── Actions ──────────────────────────────")
    for action, count in sorted(s["actions"].items()):
        pct = count / c["total"] * 100 if c["total"] > 0 else 0
        print(f"  {action:>8}: {count:>5}  ({pct:.1f}%)")

    t = s["trades"]
    print(f"\n  ── Trade Performance ────────────────────")
    if t["closed"] == 0:
        print("  No closed trades yet.")
        print("  Run the pipeline longer to generate trade data.")
    else:
        print(f"  Opened:      {t['opened']}")
        print(f"  Closed:      {t['closed']}")
        print(f"  Win rate:    {t['win_rate']*100:.1f}%  ({t['wins']}W / {t['losses']}L)")
        print(f"  Avg win:     {t['avg_win_pct']:+.2f}%")
        print(f"  Avg loss:    {t['avg_loss_pct']:+.2f}%")
        print(f"  Expectancy:  {t['expectancy_pct']:+.2f}%  per trade")
        print(f"  Best trade:  {t['best_trade_pct']:+.2f}%")
        print(f"  Worst trade: {t['worst_trade_pct']:+.2f}%")
        print(f"  Max DD:      {t['max_drawdown_pct']:.2f}%")

    if s["by_symbol"]:
        print(f"\n  ── By Symbol ────────────────────────────")
        for sym, data in s["by_symbol"].items():
            print(f"  {sym:>12}: {data['trades']}T  {data['win_rate']*100:.0f}%WR  {data['total_pnl_pct']:+.2f}% total")

    if s["by_regime"]:
        print(f"\n  ── By Regime ────────────────────────────")
        for regime, data in s["by_regime"].items():
            print(f"  {regime:>14}: {data['trades']}T  {data['win_rate']*100:.0f}%WR  {data['total_pnl_pct']:+.2f}%")

    if s["by_confidence"]:
        print(f"\n  ── By Confidence ────────────────────────")
        for bucket, data in s["by_confidence"].items():
            print(f"  {bucket:>16}: {data['trades']}T  {data['win_rate']*100:.0f}%WR  {data['avg_pnl_pct']:+.2f}% avg")

    if s["regime_distribution"]:
        print(f"\n  ── Regime Distribution ──────────────────")
        for regime, count in sorted(s["regime_distribution"].items(), key=lambda x: -x[1]):
            pct = count / c["total"] * 100 if c["total"] > 0 else 0
            print(f"  {regime:>14}: {count:>5}  ({pct:.1f}%)")

    if s["by_setup"]:
        print(f"\n  ── Setups Executed ───────────────────────")
        for setup, count in sorted(s["by_setup"].items(), key=lambda x: -x[1]):
            print(f"  {setup:>28}: {count}")

    print()
    print(f"  Full analysis saved to: {OUTPUT_FILE}")
    print("=" * 60)
    print()


if __name__ == "__main__":
    analyze()
