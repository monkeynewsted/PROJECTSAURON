"""
Sauron — Market Data
core/market_data.py

Pulls OHLCV candles and ticker data from the exchange via ccxt.
Returns plain dicts and DataFrames — no business logic here.

Three modes (chosen automatically at startup):
  1. Authenticated — full ccxt with API keys (read-only market data)
  2. Public-only  — ccxt without keys (OHLCV + tickers still work on most exchanges)
  3. Mock         — generated fake data when ccxt is not installed

The mode is logged clearly at startup so you always know what's feeding the pipeline.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger("sauron.market")

try:
    import ccxt
    HAS_CCXT = True
except ImportError:
    HAS_CCXT = False


class MarketData:
    """
    Fetches OHLCV and ticker data for watched symbols.

    Usage:
        md = MarketData(exchange_name="binance", sandbox=True)
        candles = md.fetch_candles("BTC/USDT", "15m", limit=100)
        ticker  = md.fetch_ticker("BTC/USDT")
    """

    def __init__(
        self,
        exchange_name: str = "bybit",
        sandbox: bool = False,
        api_key: str = "",
        api_secret: str = "",
        fallbacks: list[str] | None = None,
    ):
        self.exchange = None
        self.mode = "mock"
        self.active_exchange_name = ""

        if not HAS_CCXT:
            logger.warning("=" * 50)
            logger.warning("  ccxt not installed")
            logger.warning("  Market data: MOCK (generated)")
            logger.warning("  Install with: pip install ccxt")
            logger.warning("=" * 50)
            return

        has_keys = bool(api_key and api_secret)

        # Build the list of exchanges to try: primary first, then fallbacks
        to_try = [exchange_name]
        for fb in (fallbacks or []):
            if fb != exchange_name and fb not in to_try:
                to_try.append(fb)

        for name in to_try:
            exchange_class = getattr(ccxt, name, None)
            if not exchange_class:
                logger.warning("Unknown exchange '%s' — skipping", name)
                continue

            config = {"enableRateLimit": True}
            # Only apply sandbox/keys to the primary exchange
            if name == exchange_name:
                if sandbox:
                    config["sandbox"] = True
                if has_keys:
                    config["apiKey"] = api_key
                    config["secret"] = api_secret

            logger.info("Attempting exchange: %s ...", name)
            try:
                ex = exchange_class(config)
                ex.load_markets()
                self.exchange = ex
                self.active_exchange_name = name
                self.mode = "authenticated" if (name == exchange_name and has_keys) else "public"
                break
            except Exception as e:
                err_str = str(e)
                if "451" in err_str or "restricted" in err_str.lower():
                    logger.warning(
                        "  %s blocked (geo-restricted / 451). Trying next fallback...", name
                    )
                else:
                    logger.warning("  %s failed: %s. Trying next fallback...", name, err_str[:120])

        # Startup banner
        logger.info("=" * 50)
        if self.exchange:
            if self.mode == "authenticated":
                logger.info("  Exchange: %s", self.active_exchange_name)
                logger.info("  Market data: LIVE (authenticated)")
            else:
                logger.info("  Exchange: %s (public endpoints)", self.active_exchange_name)
                logger.info("  Market data: LIVE (read-only, no keys)")
            if self.active_exchange_name != exchange_name:
                logger.info("  Note: primary '%s' was unavailable, using fallback", exchange_name)
            logger.info("  Symbols loaded: %d", len(self.exchange.symbols))
        else:
            logger.warning("  All exchanges failed: %s", ", ".join(to_try))
            logger.warning("  Market data: MOCK (generated)")
            logger.warning("  To fix: set EXCHANGE_NAME in .env to a working exchange")
            logger.warning("  Options: bybit, kraken, okx, binance")
        logger.info("=" * 50)

    @property
    def is_live(self) -> bool:
        return self.exchange is not None

    def fetch_candles(
        self,
        symbol: str,
        timeframe: str = "15m",
        limit: int = 100,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV candles. Returns a DataFrame with columns:
        timestamp, open, high, low, close, volume

        Falls back to mock data if exchange is unavailable.
        """
        if self.exchange:
            return self._fetch_live_candles(symbol, timeframe, limit)
        return self._mock_candles(symbol, limit)

    def fetch_ticker(self, symbol: str) -> dict:
        """
        Fetch current ticker. Returns:
        {"symbol", "last", "bid", "ask", "volume_24h", "change_pct_24h"}
        """
        if self.exchange:
            return self._fetch_live_ticker(symbol)
        return self._mock_ticker(symbol)

    def fetch_all_tickers(self, symbols: list[str]) -> dict[str, dict]:
        """Fetch tickers for all watched symbols."""
        result = {}
        for sym in symbols:
            try:
                result[sym] = self.fetch_ticker(sym)
            except Exception as e:
                logger.error("Ticker fetch failed for %s: %s", sym, e)
        return result

    # ── Live fetching ────────────────────────────────────────

    def _fetch_live_candles(self, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        try:
            raw = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            logger.info("Fetched %d candles for %s %s", len(df), symbol, timeframe)
            return df
        except Exception as e:
            logger.error("Candle fetch failed for %s: %s — using mock", symbol, e)
            return self._mock_candles(symbol, limit)

    def _fetch_live_ticker(self, symbol: str) -> dict:
        try:
            t = self.exchange.fetch_ticker(symbol)
            return {
                "symbol": symbol,
                "last": t.get("last", 0),
                "bid": t.get("bid", 0),
                "ask": t.get("ask", 0),
                "volume_24h": t.get("baseVolume", 0),
                "change_pct_24h": t.get("percentage", 0),
            }
        except Exception as e:
            logger.error("Ticker fetch failed for %s: %s — using mock", symbol, e)
            return self._mock_ticker(symbol)

    # ── Mock data (for development without exchange) ─────────

    @staticmethod
    def _mock_candles(symbol: str, limit: int) -> pd.DataFrame:
        import numpy as np
        base_prices = {
            "BTC/USDT": 85000, "ETH/USDT": 3280, "SOL/USDT": 178,
            "AVAX/USDT": 42, "LINK/USDT": 18.5, "ARB/USDT": 1.35,
        }
        base = base_prices.get(symbol, 100)

        np.random.seed(int(time.time()) % 10000)
        returns = np.random.normal(0.0001, 0.008, limit)
        prices = base * np.cumprod(1 + returns)

        now = pd.Timestamp.now(tz="UTC")
        timestamps = pd.date_range(end=now, periods=limit, freq="15min")

        df = pd.DataFrame({
            "timestamp": timestamps,
            "open": prices,
            "high": prices * (1 + np.abs(np.random.normal(0, 0.003, limit))),
            "low": prices * (1 - np.abs(np.random.normal(0, 0.003, limit))),
            "close": prices * (1 + np.random.normal(0, 0.002, limit)),
            "volume": np.random.uniform(100, 2000, limit) * (base / 100),
        })
        return df

    @staticmethod
    def _mock_ticker(symbol: str) -> dict:
        import random
        base_prices = {
            "BTC/USDT": 85000, "ETH/USDT": 3280, "SOL/USDT": 178,
            "AVAX/USDT": 42, "LINK/USDT": 18.5, "ARB/USDT": 1.35,
        }
        base = base_prices.get(symbol, 100)
        price = base * (1 + random.gauss(0, 0.005))
        return {
            "symbol": symbol,
            "last": round(price, 2),
            "bid": round(price * 0.9999, 2),
            "ask": round(price * 1.0001, 2),
            "volume_24h": round(random.uniform(1000, 50000), 0),
            "change_pct_24h": round(random.uniform(-5, 5), 2),
        }
