"""
DataService — fetches latest 1-minute bars from Alpaca.
"""
import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

import pytz
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestBarRequest
from alpaca.data.models import Bar as AlpacaBar
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from config import config
from core.models import Bar

ET = pytz.timezone("America/New_York")

logger = logging.getLogger(__name__)
_FEED = DataFeed.SIP if config.DATA_FEED == "sip" else DataFeed.IEX


class DataService:
    def __init__(self) -> None:
        self._client = StockHistoricalDataClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_API_SECRET,
        )
        self._last_bar_ts: dict[str, datetime] = {}

    def fetch(self, symbols: Optional[list[str]] = None) -> list[Bar]:
        """
        Fetch the latest bar for each symbol. Returns only bars newer than the
        last seen timestamp to deduplicate repeated ticks.
        """
        request = StockLatestBarRequest(symbol_or_symbols=symbols or ["SPY"], feed=_FEED)
        try:
            raw = self._client.get_stock_latest_bar(request)
        except Exception:
            logger.exception("Failed to fetch latest bars")
            return []

        bars: list[Bar] = []
        for symbol, alpaca_bar in raw.items():
            bar = self._to_bar(symbol, alpaca_bar)
            last_ts = self._last_bar_ts.get(symbol)
            if last_ts is None or bar.timestamp > last_ts:
                self._last_bar_ts[symbol] = bar.timestamp
                bars.append(bar)
                logger.debug("Bar %s close=%.4f vol=%d", symbol, bar.close, bar.volume)

        return bars

    def fetch_session_bars(self, symbols: Optional[list[str]] = None) -> list[Bar]:
        """
        Fetch all 1-minute bars from today's session open (9:30 ET) up to now.
        Used on startup to warm up strategy state when the bot starts mid-session.

        Returns bars sorted by timestamp (oldest first).
        """
        symbols = symbols or ["SPY"]
        now_et = datetime.now(ET)

        # Session open: today at 9:30 ET (or yesterday if before 9:30)
        session_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
        if now_et < session_open:
            # Before today's open — fetch yesterday's session for prev_close warmup
            session_open -= timedelta(days=1)

        start = session_open.astimezone(timezone.utc)
        end = datetime.now(timezone.utc)

        logger.info(
            "Backfilling session bars: %s to %s",
            session_open.strftime("%Y-%m-%d %H:%M ET"),
            now_et.strftime("%H:%M ET"),
        )

        request = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
            feed=_FEED,
        )
        try:
            bar_set = self._client.get_stock_bars(request)
        except Exception:
            logger.exception("Failed to fetch session bars for backfill")
            return []

        bars: list[Bar] = []
        for symbol in symbols:
            try:
                raw_bars = bar_set[symbol]
            except (KeyError, IndexError):
                raw_bars = []
            for b in raw_bars:
                bars.append(self._to_bar(symbol, b))

        bars.sort(key=lambda b: b.timestamp)
        logger.info("Backfill loaded %d bars.", len(bars))
        return bars

    @staticmethod
    def _to_bar(symbol: str, b: AlpacaBar) -> Bar:
        ts = b.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return Bar(
            symbol=symbol,
            open=Decimal(str(b.open)),
            high=Decimal(str(b.high)),
            low=Decimal(str(b.low)),
            close=Decimal(str(b.close)),
            volume=int(b.volume),
            timestamp=ts,
            vwap=Decimal(str(b.vwap)) if b.vwap else None,
        )
