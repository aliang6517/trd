"""
SentimentService — computes market regime once at session open.

Runs at 9:31 AM ET (after first bar). Fetches SPY daily history and
UVXY (VIX proxy) to build a composite sentiment score:

  SPY > 200-day SMA       → +1     SPY < 200-day SMA       → -1
  SPY > 20-day SMA        → +1     SPY < 20-day SMA        → -1
  5-day return > +1%      → +1     5-day return < -1%       → -1
  Gap up > 0.3%           → +1     Gap down > -0.3%         → -1
  UVXY up > 10% today     → -1     (elevated fear)
  UVXY up > 25% today     → -1     (panic, additional -1)

Score range: -6 to +4 → mapped to regime:
  >= +2  → bullish
  -1..+1 → neutral
  <= -2  → bearish
  <= -5  → crisis

Regime is stored on SharedState and read by RiskService to adjust
position sizing and block longs in crisis mode.
"""
import logging
from datetime import datetime, timedelta, timezone

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestBarRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from config import config
from core.state import SharedState

logger = logging.getLogger(__name__)


class SentimentService:
    def __init__(self, state: SharedState) -> None:
        self._state = state
        self._client = StockHistoricalDataClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_API_SECRET,
        )

    def compute_regime(self) -> None:
        """Compute market regime and store on SharedState."""
        if not config.SENTIMENT_ENABLED:
            logger.info("Sentiment detection disabled.")
            return

        logger.info("Computing market regime ...")

        score = 0
        components: dict[str, int] = {}

        # --- Fetch SPY daily bars (last 250 trading days) ---
        try:
            spy_closes = self._fetch_daily_closes("SPY", 400)
        except Exception:
            logger.exception("Failed to fetch SPY daily bars for sentiment")
            return

        if len(spy_closes) < 20:
            logger.warning("Not enough daily data for sentiment (%d bars)", len(spy_closes))
            return

        current_close = spy_closes[-1]

        # 1. SPY vs 200-day SMA
        if len(spy_closes) >= 200:
            sma_200 = sum(spy_closes[-200:]) / 200
            if current_close > sma_200:
                score += 1
                components["spy_vs_200sma"] = +1
            else:
                score -= 1
                components["spy_vs_200sma"] = -1
            logger.debug("  200-day SMA=%.2f  close=%.2f", sma_200, current_close)

        # 2. SPY vs 20-day SMA
        sma_20 = sum(spy_closes[-20:]) / 20
        if current_close > sma_20:
            score += 1
            components["spy_vs_20sma"] = +1
        else:
            score -= 1
            components["spy_vs_20sma"] = -1
        logger.debug("  20-day SMA=%.2f  close=%.2f", sma_20, current_close)

        # 3. 5-day return
        if len(spy_closes) >= 6:
            five_day_return = (spy_closes[-1] - spy_closes[-6]) / spy_closes[-6]
            if five_day_return > 0.01:
                score += 1
                components["5d_return"] = +1
            elif five_day_return < -0.01:
                score -= 1
                components["5d_return"] = -1
            else:
                components["5d_return"] = 0
            logger.debug("  5-day return=%.2f%%", five_day_return * 100)

        # 4. Opening gap (today's open vs yesterday's close)
        try:
            today_open = self._fetch_today_open("SPY")
            if today_open and len(spy_closes) >= 2:
                prev_close = spy_closes[-1]  # most recent daily close (yesterday)
                gap_pct = (today_open - prev_close) / prev_close
                if gap_pct > 0.003:
                    score += 1
                    components["gap"] = +1
                elif gap_pct < -0.003:
                    score -= 1
                    components["gap"] = -1
                else:
                    components["gap"] = 0
                logger.debug("  Gap=%.2f%%  open=%.2f  prev_close=%.2f", gap_pct * 100, today_open, prev_close)
        except Exception:
            logger.warning("Could not compute opening gap")
            components["gap"] = 0

        # 5. UVXY (VIX proxy) — daily % change
        try:
            uvxy_change = self._fetch_uvxy_change()
            if uvxy_change is not None:
                if uvxy_change > 0.25:
                    score -= 2  # panic
                    components["uvxy"] = -2
                elif uvxy_change > 0.10:
                    score -= 1  # elevated fear
                    components["uvxy"] = -1
                else:
                    components["uvxy"] = 0
                logger.debug("  UVXY change=%.2f%%", uvxy_change * 100)
        except Exception:
            logger.warning("Could not fetch UVXY data")
            components["uvxy"] = 0

        # --- Map score to regime ---
        if score <= config.SENTIMENT_CRISIS_THRESHOLD:
            regime = "crisis"
        elif score <= config.SENTIMENT_BEARISH_THRESHOLD:
            regime = "bearish"
        elif score >= config.SENTIMENT_BULLISH_THRESHOLD:
            regime = "bullish"
        else:
            regime = "neutral"

        self._state.sentiment_score = score
        self._state.regime = regime
        self._state.sentiment_computed = True

        logger.info(
            "=== Market Regime: %s (score=%d) ===  components=%s",
            regime.upper(), score, components,
        )

    # ------------------------------------------------------------------
    # Data fetching helpers
    # ------------------------------------------------------------------

    def _fetch_daily_closes(self, symbol: str, days: int) -> list[float]:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        request = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            feed=DataFeed.IEX,
        )
        bar_set = self._client.get_stock_bars(request)
        closes = []
        try:
            for b in bar_set[symbol]:
                closes.append(float(b.close))
        except (KeyError, IndexError):
            pass
        return closes

    def _fetch_today_open(self, symbol: str) -> float | None:
        """Get today's opening price from the latest bar."""
        request = StockLatestBarRequest(
            symbol_or_symbols=[symbol],
            feed=DataFeed.IEX,
        )
        try:
            raw = self._client.get_stock_latest_bar(request)
            bar = raw.get(symbol)
            if bar:
                return float(bar.open)
        except Exception:
            pass
        return None

    def _fetch_uvxy_change(self) -> float | None:
        """Get UVXY's % change from prior close to current price."""
        symbol = config.SENTIMENT_VIX_SYMBOL

        # Get latest bar for current price
        latest_request = StockLatestBarRequest(
            symbol_or_symbols=[symbol],
            feed=DataFeed.IEX,
        )
        raw = self._client.get_stock_latest_bar(latest_request)
        latest = raw.get(symbol)
        if not latest:
            return None
        current_price = float(latest.close)

        # Get yesterday's close from daily bars
        closes = self._fetch_daily_closes(symbol, 10)
        if not closes:
            return None

        prev_close = closes[-1]
        if prev_close == 0:
            return None

        return (current_price - prev_close) / prev_close
