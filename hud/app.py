"""
Sauron — HUD Server (clean rebuild)
hud/app.py

Reads data/hud_state.json written by pipeline.py each cycle.
If no state file exists, shows a waiting screen.
No mock generators. No fake data. Just reads and serves.

Run:
    python -m hud.app
    # → http://localhost:5050
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, render_template, jsonify, request

app = Flask(__name__, template_folder="templates", static_folder="static")

STATE_PATH = Path("data/hud_state.json")
CLOSE_REQUESTS_PATH = Path("data/close_requests.json")


def _read_state() -> dict:
    """Read pipeline state or return a waiting placeholder."""
    try:
        if STATE_PATH.exists():
            data = json.loads(STATE_PATH.read_text())
            # Ensure new fields exist even if pipeline wrote old format
            data.setdefault("risk_verdict", {"status": "not_evaluated", "reasons": []})
            data.setdefault("execution_status", {"status": "no_trade", "symbol": None, "side": None, "size_usd": 0})
            data.setdefault("chart_data", [])
            data.setdefault("trade_history", [])
            data.setdefault("positions", [])
            data.setdefault("scope_targets", [])
            data.setdefault("left_feed", [])
            data.setdefault("right_feed", [])
            return data
    except (json.JSONDecodeError, OSError):
        pass

    # Waiting state
    now = datetime.now(timezone.utc)
    return {
        "meta": {"cycle_id": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "cycle_count": 0,
                 "brain_status": "waiting", "market_data_mode": "none", "uptime_hours": 0},
        "top_stats": {"signals_24h": 0, "cycles_run": 0, "volume_tracked": 0, "symbols_active": 0},
        "regime": {"label": "waiting", "threat_level": 0},
        "portfolio": {"equity_usd": 0, "daily_pnl_pct": 0, "daily_pnl_usd": 0,
                      "total_pnl_pct": 0, "total_pnl_usd": 0, "starting_equity_usd": 0,
                      "open_exposure_pct": 0, "win_rate": 0, "total_trades": 0, "sharpe": 0},
        "brain": {"action": "hold", "confidence": 0, "top_symbol": None, "setup_name": None,
                  "thesis": None, "wait_reason": "Waiting for pipeline. Run: python pipeline.py",
                  "notes_for_hud": "Pipeline not running. Standing by."},
        "risk_verdict": {"status": "not_evaluated", "reasons": []},
        "execution_status": {"status": "no_trade", "symbol": None, "side": None, "size_usd": 0},
        "focus": {"symbol": "—", "price": 0, "change_pct": 0},
        "scope_targets": [], "positions": [], "left_feed": [], "right_feed": [],
        "chart_data": [], "trade_history": [],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    return jsonify(_read_state())


@app.route("/api/close", methods=["POST"])
def api_close():
    """
    Queue a close request for the pipeline to pick up next cycle.
    Writes to data/close_requests.json — pipeline reads and clears it.

    Expects JSON body: {"symbol": "BTC/USDT"}
    """
    try:
        body = request.get_json(silent=True) or {}
        symbol = body.get("symbol", "").strip()

        if not symbol:
            return jsonify({"ok": False, "error": "missing symbol"}), 400

        # Normalize: ensure it ends with /USDT
        if "/" not in symbol:
            symbol = symbol + "/USDT"

        print(f"[HUD] Close request received: {symbol}")

        # Read existing requests
        pending = []
        if CLOSE_REQUESTS_PATH.exists():
            try:
                pending = json.loads(CLOSE_REQUESTS_PATH.read_text())
            except json.JSONDecodeError:
                pending = []

        # Add if not already queued
        if symbol not in pending:
            pending.append(symbol)
            Path("data").mkdir(exist_ok=True)
            CLOSE_REQUESTS_PATH.write_text(json.dumps(pending))
            print(f"[HUD] Queued: {pending}")
        else:
            print(f"[HUD] Already queued: {symbol}")

        return jsonify({"ok": True, "symbol": symbol, "queued": pending})
    except Exception as e:
        print(f"[HUD] Close error: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    print("\n  SAURON HUD — http://localhost:5050")
    print("  Reads: data/hud_state.json\n")
    app.run(host="127.0.0.1", port=5050, debug=True)
