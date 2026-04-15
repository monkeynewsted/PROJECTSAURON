# SAURON

A hybrid crypto trading bot where **Claude is the strategist** and **Python is the deterministic executor**. Paper-trading only.

---

## Architecture

```
Market Data ──► Indicators ──► Signal Engine ──► Candidates
                                                     │
                      ┌──────────────────────────────┤
                      ▼                              ▼
              Fast Signal Engine          Claude Brain (advisor)
              (<1ms, local)               (5-15s, strategic)
                      │                              │
                      └──────────────┬───────────────┘
                                     ▼
                              Risk Manager (veto power)
                                     │
                                     ▼
                              Paper Execution
                                     │
                                     ▼
                      JSONL Logs + HUD State + Analyzer
```

Claude advises. Python enforces. The risk manager cannot be overridden.

---

## Modules

| File | Role |
|---|---|
| `pipeline.py` | Main orchestrator loop — one cycle per interval |
| `config.py` | All tunable parameters (risk limits, watchlist, leverage) |
| `analyzer.py` | Paper-trading performance analysis from JSONL logs |
| `core/market_data.py` | ccxt exchange connection with geo-aware fallback chain |
| `core/indicators.py` | RSI, EMA, MACD, ATR, Bollinger, support/resistance |
| `core/signal_engine.py` | Pattern detection (4 detectors) |
| `core/fast_signals.py` | Sub-millisecond local signals that bypass Claude |
| `core/claude_brain.py` | Claude API client with retry, cooldown, deterministic fallback |
| `core/risk_manager.py` | Hard limits, position sizing, leverage guards |
| `core/execution.py` | Paper order management, trailing stops, take-profit |
| `core/portfolio.py` | Position + equity tracking with leverage support |
| `core/decision_log.py` | Structured JSONL audit logs |
| `schemas/` | Pydantic models for Claude's JSON contract |
| `hud/` | Flask dashboard with Sauron-themed terminal UI |

---

## Features

- **Claude as strategic brain** — regime analysis, setup evaluation, conviction scoring
- **Fast signal path** — strong setups trade in under a millisecond without waiting for Claude
- **Deterministic fallback** — when Claude is rate-limited or down, a local rule-based engine takes over
- **Cooldown system** — repeated API failures pause Claude calls for 60s to avoid hammering the API
- **Risk controls (cannot be bypassed):**
  - Max position size (% of equity)
  - Max total exposure
  - Daily drawdown kill switch
  - Min stop distance (noise floor)
  - Min risk:reward ratio
  - Confidence threshold
  - Short-trade filter (higher bar for shorts)
  - Loss cooldown
- **Trade management:**
  - Configurable minimum hold time (grace period)
  - Trailing stops
  - Take-profit exits
  - Emergency exits during grace period
- **Swing and scalp modes** with separate TP/SL, leverage, and position sizing
- **Leverage system** with mode-aware defaults (1x swing, 3x scalp, 5x hard cap)
- **Live HUD** with Eye-of-Sauron radar scope, fire-beam scan, 3-layer decision display (directive → risk → execution)
- **Manual close** — close any position from the HUD
- **JSONL audit log** for every cycle, trade, and error
- **Analyzer** for win rate, expectancy, max drawdown, breakdowns by symbol/regime/confidence

---

## Setup

```bash
# 1. Clone and enter
git clone https://github.com/YOUR_USERNAME/PROJECTSAURON.git
cd PROJECTSAURON

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### Environment variables

```bash
ANTHROPIC_API_KEY=sk-ant-...        # required for Claude brain
SAURON_MODEL=claude-sonnet-4-20250514
SAURON_MAX_RETRIES=2
SAURON_TEMPERATURE=0.2

# Optional — public market data works without exchange keys
EXCHANGE_NAME=bybit                 # fallback chain: kraken, okx, binance
EXCHANGE_API_KEY=
EXCHANGE_API_SECRET=
```

---

## Usage

### Run the pipeline (main trading loop)

```bash
python pipeline.py
```

Startup logs confirm whether Claude is active, which exchange is connected, and whether the bot is in paper mode.

### Run the HUD (dashboard, in a separate terminal)

```bash
python -m hud.app
# → http://localhost:5050
```

The HUD reads pipeline state from `data/hud_state.json` and auto-refreshes every 4 seconds. If the pipeline isn't running, it shows a waiting state.

### Analyze performance

```bash
python analyzer.py
```

Outputs win rate, expectancy, drawdown, and breakdowns to the terminal. Also writes `data/analysis.json`.

---

## Configuration highlights

All parameters live in `config.py`. Key fields:

```python
# Risk (hard limits — cannot be overridden)
max_position_pct = 10.0           # % of equity per position
max_total_exposure_pct = 40.0
max_daily_loss_pct = 5.0          # daily kill switch
min_confidence = 5
min_stop_distance_pct = 1.5       # floor for stops
min_risk_reward = 1.5

# Trade management
min_hold_minutes = 30             # grace period before stops can trigger
tp_multiplier = 2.0               # take-profit at stop_dist × this
short_min_confidence = 7          # shorts need higher conviction
shorts_enabled = True

# Fast signals / scalp mode
fast_signals_enabled = True
scalp_mode_enabled = False        # off by default
scalp_tp_pct = 1.0
scalp_sl_pct = 0.5

# Leverage
swing_leverage = 1.0
scalp_leverage = 3.0
max_leverage = 5.0                # absolute cap
leverage_min_confidence = 6
leverage_min_volume_ratio = 1.5
leverage_require_trend = True
```

---

## Safety

- **Paper trading only.** `execution.py` has no live order path implemented. The `if self.paper:` branch handles everything; the `else:` branch is a placeholder that logs an error and refuses.
- **Every decision is logged** to `data/decisions.jsonl` with full context including Claude's reasoning, risk verdict, and execution outcome.
- **Secrets are excluded from git** via `.gitignore` — `.env` and `data/*.jsonl` never get committed.
- **Claude's output is validated** at three layers: JSON parse, Pydantic schema, semantic price logic.
- **Cooldown after losses** prevents revenge trading.

---

## Status

Actively iterating in paper mode. Live trading is intentionally not implemented.

---

## License

Personal project. Not financial advice.
