"""
Sauron — Pipeline Orchestrator
pipeline.py

The main loop. Each cycle:
  1. Pull market data
  2. Compute indicators
  3. Detect setups → build candidates
  4. Summarize market state
  5. Send context to Claude → receive decision
  6. Validate decision
  7. Risk manager approves or blocks
  8. Execution layer acts or does nothing
  9. Log everything
  10. Sleep until next cycle

Run:
    python pipeline.py
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from config import CONFIG
from core.market_data import MarketData
from core import indicators
from core.signal_engine import scan_all_symbols
from core.claude_brain import run_cycle as brain_run_cycle, get_stats as brain_stats, safe_hold
from core.fast_signals import evaluate_fast_signals, detect_market_mode
from core.risk_manager import RiskManager
from core.execution import Execution
from core.portfolio import Portfolio
from core import decision_log

logger = logging.getLogger("sauron.pipeline")

# Shared state file — HUD reads this
HUD_STATE_PATH = Path("data/hud_state.json")


def _mask_key(key: str) -> str:
    """Show first 10 chars of a key, mask the rest."""
    if not key:
        return "(not set)"
    if len(key) <= 12:
        return key[:4] + "..."
    return key[:10] + "..." + key[-4:]


def _log_startup_diagnostics():
    """
    Log everything you need to diagnose startup issues at a glance:
    dotenv status, API key presence, exchange selection, mode.
    """
    import os
    from pathlib import Path as P

    env_path = P(".env")
    env_loaded = env_path.exists()

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    model = os.environ.get("SAURON_MODEL", "claude-sonnet-4-20250514")

    logger.info("=" * 60)
    logger.info("  SAURON — Pipeline Starting")
    logger.info("=" * 60)

    # .env status
    if env_loaded:
        logger.info("  .env file:       LOADED (%s)", env_path.resolve())
    else:
        logger.warning("  .env file:       NOT FOUND (using environment variables only)")

    # Claude API
    if api_key:
        logger.info("  ANTHROPIC_API_KEY: present (%s)", _mask_key(api_key))
        logger.info("  Claude model:      %s", model)
        logger.info("  Claude mode:       ACTIVE")
    else:
        logger.warning("  ANTHROPIC_API_KEY: NOT SET")
        logger.warning("  Claude mode:       FALLBACK (safe-hold every cycle)")
        logger.warning("  Fix: add ANTHROPIC_API_KEY to .env or environment")

    # Exchange
    logger.info("  Exchange primary:  %s (sandbox=%s)", CONFIG.exchange.name, CONFIG.exchange.sandbox)
    logger.info("  Exchange fallbacks:%s", CONFIG.exchange.fallbacks)

    # Pipeline config
    logger.info("  Watchlist:         %s", CONFIG.watchlist)
    logger.info("  Timeframe:         %s", CONFIG.timeframe)
    logger.info("  Cycle interval:    %ds", CONFIG.cycle_interval_s)
    logger.info("  Paper trading:     %s", CONFIG.paper_trading)
    logger.info("  Starting equity:   $%s", f"{CONFIG.paper_equity_usd:,.0f}")
    logger.info("=" * 60)


def run_pipeline():
    """Initialize all modules and run the main trading loop."""

    # ── Setup logging ────────────────────────────────────────
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── Startup diagnostics ────────────────────────────────────
    _log_startup_diagnostics()

    # ── Initialize modules ───────────────────────────────────
    market = MarketData(
        exchange_name=CONFIG.exchange.name,
        sandbox=CONFIG.exchange.sandbox,
        api_key=CONFIG.exchange.api_key,
        api_secret=CONFIG.exchange.api_secret,
        fallbacks=CONFIG.exchange.fallbacks,
    )
    portfolio = Portfolio(starting_equity=CONFIG.paper_equity_usd)
    risk_mgr = RiskManager(CONFIG.risk)
    executor = Execution(portfolio, paper=CONFIG.paper_trading)

    cycle_count = 0

    # ── Main Loop ────────────────────────────────────────────
    while True:
        cycle_count += 1
        cycle_start = time.monotonic()
        cycle_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        logger.info("─── Cycle %d (%s) ───", cycle_count, cycle_id)

        try:
            result = run_one_cycle(
                cycle_id=cycle_id,
                market=market,
                portfolio=portfolio,
                risk_mgr=risk_mgr,
                executor=executor,
            )

            duration = time.monotonic() - cycle_start

            # ── Log the cycle ────────────────────────────────
            decision_log.log_cycle(
                cycle_id=cycle_id,
                regime=result["regime"],
                candidates_count=result["candidates_count"],
                decision=result["decision"],
                risk_verdict=result.get("risk_verdict"),
                execution_result=result.get("execution_result"),
                brain_stats=brain_stats(),
                duration_s=duration,
            )

            # ── Terminal summary ─────────────────────────────
            decision = result["decision"]
            verdict = result.get("risk_verdict")
            exec_result = result.get("execution_result")

            if exec_result and exec_result.get("executed"):
                print(decision_log.format_accepted(decision, verdict, exec_result))
                decision_log.log_trade(exec_result)
            elif verdict and not verdict.get("approved", True):
                print(decision_log.format_rejected(decision, verdict))
            else:
                print(decision_log.format_no_trade(decision))

            # ── Write shared state for HUD ────────────────────
            _write_hud_state(result, cycle_count, market, duration)

            logger.info("Cycle completed in %.1fs", duration)

        except KeyboardInterrupt:
            logger.info("Shutdown requested — exiting cleanly")
            break
        except Exception as e:
            logger.error("Cycle failed: %s", e, exc_info=True)
            decision_log.log_error(cycle_id, "cycle_crash", str(e))

        # ── Sleep ────────────────────────────────────────────
        elapsed = time.monotonic() - cycle_start
        sleep_time = max(0, CONFIG.cycle_interval_s - elapsed)
        if sleep_time > 0:
            logger.info("Sleeping %.0fs until next cycle...", sleep_time)
            time.sleep(sleep_time)


def _build_trade_history() -> list[dict]:
    """
    Read trades.jsonl and pair opens with closes to build completed trade records.
    Returns most recent first, max 50 trades.
    """
    trades_path = Path("data/trades.jsonl")
    if not trades_path.exists():
        return []

    raw = []
    with open(trades_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    raw.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    # Separate opens and closes
    opens: dict[str, dict] = {}  # symbol → most recent open
    completed: list[dict] = []

    for t in raw:
        sym = t.get("symbol", "")
        if "entry_price" in t and "pnl_pct" not in t:
            # This is an open
            opens[sym] = t
        elif "pnl_pct" in t and "result" in t:
            # This is a close — match it to the open
            entry = opens.pop(sym, {})
            completed.append({
                "symbol": sym,
                "side": entry.get("side", "?").upper(),
                "entry_price": entry.get("entry_price", 0),
                "stop_price": entry.get("stop_price", 0),
                "exit_price": t.get("exit_price", 0),
                "pnl_pct": t.get("pnl_pct", 0),
                "result": t.get("result", "?"),
                "reason": t.get("reason", ""),
                "size_usd": entry.get("size_usd", 0),
                "closed_at": t.get("timestamp", ""),
            })

    # Most recent first, max 50
    completed.reverse()
    return completed[:50]


def _candles_for_hud(all_candles: dict, symbol: str) -> list[dict]:
    """Convert a symbol's DataFrame of candles into the JSON list the HUD chart expects."""
    import pandas as pd

    df = all_candles.get(symbol)
    if df is None or df.empty:
        return []

    records = []
    for _, row in df.iterrows():
        ts = row["timestamp"]
        if isinstance(ts, pd.Timestamp):
            ts = ts.isoformat()
        records.append({
            "time": str(ts),
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
            "volume": round(float(row["volume"]), 0),
        })
    return records


def _format_risk_for_hud(risk_verdict: dict | None) -> dict:
    """Flatten risk verdict into a HUD-friendly shape."""
    if risk_verdict is None:
        return {"status": "not_evaluated", "reasons": []}
    return {
        "status": "approved" if risk_verdict.get("approved") else "rejected",
        "reasons": risk_verdict.get("reject_reasons", []),
        "position_size_usd": risk_verdict.get("position_size_usd", 0),
    }


def _format_exec_for_hud(exec_result: dict | None, brain_action: str) -> dict:
    """Determine final execution status for the HUD."""
    if exec_result and exec_result.get("executed"):
        return {
            "status": "executed",
            "symbol": exec_result.get("symbol"),
            "side": exec_result.get("side"),
            "size_usd": exec_result.get("size_usd", 0),
        }
    if brain_action in ("buy", "sell", "reduce", "exit"):
        # Brain wanted a trade but it didn't execute (risk rejected or error)
        return {"status": "blocked", "symbol": None, "side": None, "size_usd": 0}
    return {"status": "no_trade", "symbol": None, "side": None, "size_usd": 0}


def _write_hud_state(result: dict, cycle_count: int, market: MarketData, duration: float):
    """
    Write the latest pipeline state to data/hud_state.json.
    The HUD reads this file on each poll instead of generating mock data.
    Atomic write (write to tmp then rename) to avoid partial reads.
    """
    import math

    decision = result["decision"]
    portfolio = result["portfolio"]
    prices = result["prices"]
    candidates = result.get("candidates", [])

    # Build scope targets from watchlist prices + candidates
    scope_targets = []
    for i, sym in enumerate(CONFIG.watchlist):
        price = prices.get(sym, 0)
        # Spread targets around the scope evenly
        angle = (360 / max(len(CONFIG.watchlist), 1)) * i + (hash(sym) % 30)
        # Distance from center based on whether it's a candidate
        cand_match = next((c for c in candidates if c["symbol"] == sym), None)
        strength = cand_match["signal_strength"] if cand_match else 0.0
        dist = 30 + (1 - strength) * 50  # stronger signals closer to center
        scope_targets.append({
            "symbol": sym,
            "angle": round(angle % 360, 1),
            "distance": round(dist, 1),
            "strength": round(strength, 2),
            "price": price,
            "change_pct": 0.0,  # would need previous price to compute
        })

    # Build feed events from recent decision log
    events = []
    action = decision.get("action", "hold")
    symbol = decision.get("top_symbol")
    conf = decision.get("confidence", 0)
    now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")

    events.append({
        "time": now_str,
        "type": "system",
        "msg": f"Cycle {cycle_count} completed — {duration:.1f}s",
    })
    events.append({
        "time": now_str,
        "type": "brain",
        "msg": f"action={action} symbol={symbol or '—'} conviction={conf}/10",
    })
    if candidates:
        events.append({
            "time": now_str,
            "type": "signal",
            "msg": f"{len(candidates)} candidate setups detected",
        })
    verdict = result.get("risk_verdict")
    if verdict:
        status = "approved" if verdict.get("approved") else "rejected"
        reasons = ", ".join(verdict.get("reject_reasons", [])) or "OK"
        events.append({
            "time": now_str,
            "type": "risk",
            "msg": f"{symbol} {status} — {reasons}",
        })
    exec_result = result.get("execution_result")
    if exec_result and exec_result.get("executed"):
        events.append({
            "time": now_str,
            "type": "trade",
            "msg": f"{exec_result['symbol']} {exec_result['side'].upper()} opened — ${exec_result['size_usd']:,.0f}",
        })
    for s in result.get("stops_triggered", []):
        events.append({
            "time": now_str,
            "type": "trade",
            "msg": f"{s['symbol']} stop hit — {s.get('result', '?')} {s.get('pnl_pct', 0):+.2f}%",
        })

    # Build trade history from logs
    trade_history = _build_trade_history()
    total_trades = len(trade_history)
    wins = sum(1 for t in trade_history if t["result"] == "win")
    win_rate = round(wins / total_trades, 2) if total_trades > 0 else 0

    # Compute total PnL
    equity = portfolio.get("equity_usd", CONFIG.paper_equity_usd)
    total_pnl_usd = equity - CONFIG.paper_equity_usd
    total_pnl_pct = (total_pnl_usd / CONFIG.paper_equity_usd * 100) if CONFIG.paper_equity_usd > 0 else 0

    # Threat level from regime
    regime = result.get("regime", "unknown")
    threat_map = {"capitulation": 9, "euphoria": 8, "volatile": 7,
                  "trending_down": 5, "trending_up": 3, "ranging": 2}
    threat_level = threat_map.get(regime, 5)

    # Focus symbol — pick top candidate or first watchlist symbol
    focus_sym = symbol or (candidates[0]["symbol"] if candidates else CONFIG.watchlist[0])
    focus_price = prices.get(focus_sym, 0)

    state = {
        "meta": {
            "cycle_id": result["cycle_id"],
            "cycle_count": cycle_count,
            "brain_status": "online" if decision.get("_valid") else "fallback",
            "market_data_mode": market.mode,
            "uptime_hours": round(cycle_count * CONFIG.cycle_interval_s / 3600, 1),
        },
        "top_stats": {
            "signals_24h": len(candidates),
            "cycles_run": cycle_count,
            "volume_tracked": 0,
            "symbols_active": len(CONFIG.watchlist),
        },
        "regime": {
            "label": regime,
            "threat_level": threat_level,
            "market_mode": detect_market_mode(result.get("all_indicators", {})),
        },
        "portfolio": {
            "equity_usd": equity,
            "daily_pnl_pct": portfolio.get("daily_pnl_pct", 0),
            "daily_pnl_usd": round(equity * portfolio.get("daily_pnl_pct", 0) / 100, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "total_pnl_usd": round(total_pnl_usd, 2),
            "starting_equity_usd": CONFIG.paper_equity_usd,
            "open_exposure_pct": portfolio.get("open_exposure_pct", 0),
            "win_rate": win_rate,
            "total_trades": total_trades,
            "sharpe": 0,
        },
        "brain": {
            "action": action,
            "confidence": conf,
            "top_symbol": symbol,
            "setup_name": decision.get("setup_name"),
            "thesis": decision.get("thesis"),
            "wait_reason": decision.get("wait_reason"),
            "notes_for_hud": decision.get("notes_for_hud", ""),
        },
        # These two fields let the HUD distinguish directive vs outcome
        "risk_verdict": _format_risk_for_hud(result.get("risk_verdict")),
        "execution_status": _format_exec_for_hud(result.get("execution_result"), action),
        "focus": {
            "symbol": focus_sym,
            "price": focus_price,
            "change_pct": 0,
        },
        "scope_targets": scope_targets,
        "positions": [
            {
                "symbol": p.get("symbol", ""),
                "side": p.get("side", "long").upper(),
                "size_usd": p.get("size_usd", 0),
                "entry_price": p.get("entry_price", 0),
                "pnl_pct": p.get("unrealized_pnl_pct", 0),
            }
            for p in result.get("open_positions", [])
        ],
        "left_feed": events,
        "right_feed": [],
        "chart_data": _candles_for_hud(result.get("all_candles", {}), focus_sym),
        "trade_history": trade_history,
    }

    try:
        Path("data").mkdir(exist_ok=True)
        tmp_path = HUD_STATE_PATH.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            json.dump(state, f, default=str)
        tmp_path.rename(HUD_STATE_PATH)
    except Exception as e:
        logger.warning("Failed to write HUD state: %s", e)


def run_one_cycle(
    cycle_id: str,
    market: MarketData,
    portfolio: Portfolio,
    risk_mgr: RiskManager,
    executor: Execution,
) -> dict:
    """
    Execute one full pipeline cycle. Returns a result dict with all
    intermediate outputs for logging and HUD consumption.

    This function NEVER raises — all errors are caught and result
    in a safe_hold fallback.
    """

    # ══════════════════════════════════════════════════════════
    # STEP 1: Pull market data
    # ══════════════════════════════════════════════════════════
    all_candles: dict = {}
    for symbol in CONFIG.watchlist:
        df = market.fetch_candles(symbol, CONFIG.timeframe, CONFIG.candle_lookback)
        if not df.empty:
            all_candles[symbol] = df

    prices = {}
    for symbol in CONFIG.watchlist:
        ticker = market.fetch_ticker(symbol)
        prices[symbol] = ticker["last"]

    logger.info("Step 1: Market data for %d symbols", len(all_candles))

    # ══════════════════════════════════════════════════════════
    # STEP 2: Compute indicators
    # ══════════════════════════════════════════════════════════
    all_indicators: dict = {}
    for symbol, df in all_candles.items():
        try:
            all_indicators[symbol] = indicators.compute_all(df)
        except Exception as e:
            logger.warning("Indicator computation failed for %s: %s", symbol, e)

    logger.info("Step 2: Indicators for %d symbols", len(all_indicators))

    # ══════════════════════════════════════════════════════════
    # STEP 3: Build setup candidates
    # ══════════════════════════════════════════════════════════
    candidates = scan_all_symbols(all_indicators, CONFIG.timeframe)
    logger.info("Step 3: %d candidate setups found", len(candidates))

    # ══════════════════════════════════════════════════════════
    # STEP 4: Summarize market state
    # ══════════════════════════════════════════════════════════
    regime = indicators.detect_regime(all_indicators)
    port_snap = portfolio.snapshot(prices)
    open_positions = portfolio.open_positions_as_dicts(prices)
    recent_trades = portfolio.recent_trades(limit=10)

    # Detect market mode for strategy selection
    market_mode = detect_market_mode(all_indicators)

    logger.info(
        "Step 4: Regime=%s | Mode=%s | Equity=$%.0f | Exposure=%.1f%% | Positions=%d",
        regime, market_mode, port_snap["equity_usd"], port_snap["open_exposure_pct"],
        port_snap["position_count"],
    )

    # ══════════════════════════════════════════════════════════
    # STEP 4b: Fast signal check (BEFORE Claude — zero latency)
    # ══════════════════════════════════════════════════════════
    fast_decision = evaluate_fast_signals(
        all_indicators=all_indicators,
        regime=regime,
        open_position_symbols=list(portfolio.positions.keys()),
        risk_cfg=CONFIG.risk,
    )

    if fast_decision:
        source = fast_decision.get("_source", "fast")
        logger.info(
            "Step 4b: FAST SIGNAL fired — %s %s (source=%s, skipping Claude)",
            fast_decision["action"], fast_decision["top_symbol"], source,
        )
        # Use fast decision — Claude is skipped entirely for speed
        decision = fast_decision
    else:
        # ══════════════════════════════════════════════════════
        # STEP 5: Send context to Claude → receive decision
        # ══════════════════════════════════════════════════════
        decision = brain_run_cycle(
            cycle_id=cycle_id,
            equity_usd=port_snap["equity_usd"],
            open_exposure_pct=port_snap["open_exposure_pct"],
            daily_pnl_pct=port_snap["daily_pnl_pct"],
            available_margin_pct=port_snap["available_margin_pct"],
            open_positions=open_positions,
            regime=regime,
            candidates=candidates,
            recent_trades=recent_trades,
        )

    source = decision.get("_source", "claude")
    logger.info(
        "Step 5: Decision source=%s action=%s symbol=%s conf=%d",
        source, decision.get("action"), decision.get("top_symbol"),
        decision.get("confidence", 0),
    )

    # ══════════════════════════════════════════════════════════
    # STEP 6 + 7: Validate + Risk check
    # ══════════════════════════════════════════════════════════
    risk_verdict_dict = None
    execution_result = None

    is_trade = decision.get("_is_trade", False)

    if is_trade:
        verdict = risk_mgr.evaluate(
            decision=decision,
            portfolio=port_snap,
            prices=prices,
            open_position_symbols=list(portfolio.positions.keys()),
        )
        risk_verdict_dict = verdict.to_dict()

        logger.info(
            "Step 7: Risk verdict=%s %s",
            "APPROVED" if verdict.approved else "REJECTED",
            verdict.reject_reasons if not verdict.approved else
            f"size=${verdict.position_size_usd:.0f}",
        )

        # ══════════════════════════════════════════════════════
        # STEP 8: Execute or skip
        # ══════════════════════════════════════════════════════
        if verdict.approved:
            current_price = prices.get(decision.get("top_symbol", ""), 0)
            execution_result = executor.open_trade(
                decision=decision,
                verdict=verdict,
                current_price=current_price,
            )
            logger.info("Step 8: Trade executed=%s", execution_result.get("executed"))
        else:
            reject_reasons = verdict.reject_reasons or []
            if any("exposure" in r for r in reject_reasons):
                no_trade_cat = "exposure_limit"
            elif any("positions" in r.lower() or "position" in r.lower() for r in reject_reasons):
                no_trade_cat = "position_limit"
            else:
                no_trade_cat = "risk_rejected"
            logger.info("Step 8: NO TRADE — reason=%s (%s)", no_trade_cat, "; ".join(reject_reasons))

    else:
        # Explicit no-trade reason for debugging
        no_trade_reason = "unknown"
        src = decision.get("_source", "?")
        action = decision.get("action", "?")
        wait = decision.get("wait_reason", "")

        if not all_candles:
            no_trade_reason = "market_data_missing"
        elif not candidates:
            no_trade_reason = "no_setup"
        elif src == "fallback" and not decision.get("_is_trade"):
            no_trade_reason = "fallback_hold"
        elif action in ("hold", "ignore") and "Claude" in (wait or ""):
            no_trade_reason = "claude_failed"
        elif action in ("hold", "ignore"):
            no_trade_reason = "no_setup"
        else:
            no_trade_reason = "invalid_decision"

        logger.info("Steps 6-8: NO TRADE — reason=%s (action=%s, source=%s)", no_trade_reason, action, src)

    # ── Process manual close requests from HUD ────────────────
    close_requests_path = Path("data/close_requests.json")
    manual_closed = []
    if close_requests_path.exists():
        try:
            to_close = json.loads(close_requests_path.read_text())
            close_requests_path.unlink()  # clear immediately
            logger.info("Processing %d manual close request(s): %s", len(to_close), to_close)
            logger.info("Current positions: %s", list(portfolio.positions.keys()))
            for sym in to_close:
                # Normalize symbol format
                sym = sym.strip()
                if "/" not in sym:
                    sym = sym + "/USDT"

                if sym in portfolio.positions:
                    cp = prices.get(sym, portfolio.positions[sym].entry_price)
                    result = executor.close_trade(sym, cp, reason="manual_close")
                    if result:
                        manual_closed.append(result)
                        decision_log.log_trade(result)
                        logger.info("Manual close: %s → %s %+.2f%%", sym, result["result"], result["pnl_pct"])
                        if result.get("result") == "loss":
                            risk_mgr.record_loss()
                else:
                    logger.warning(
                        "Manual close requested for '%s' but no position found. "
                        "Open positions: %s", sym, list(portfolio.positions.keys())
                    )
        except Exception as e:
            logger.warning("Failed to process close requests: %s", e)

    # ── Check stops on existing positions ────────────────────
    stopped = executor.check_stops(prices)
    for s in stopped:
        decision_log.log_trade(s)
        if s.get("result") == "loss":
            risk_mgr.record_loss()
    stopped.extend(manual_closed)

    # ══════════════════════════════════════════════════════════
    # RETURN — everything the logger and HUD need
    # ══════════════════════════════════════════════════════════
    return {
        "cycle_id": cycle_id,
        "regime": regime,
        "candidates_count": len(candidates),
        "candidates": candidates,
        "decision": decision,
        "risk_verdict": risk_verdict_dict,
        "execution_result": execution_result,
        "portfolio": port_snap,
        "prices": prices,
        "stops_triggered": stopped,
        "open_positions": open_positions,
        "all_candles": all_candles,
        "all_indicators": all_indicators,
    }


# ═════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_pipeline()
