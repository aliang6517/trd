"""
Oversold Bounce Strategy (Swing / Multi-Day)
---------------------------------------------
Buys SPY when the 2-period daily RSI drops below a threshold while price
remains above the 200-day simple moving average (confirming uptrend).

This is a mean-reversion swing trade: short-term oversold conditions in a
long-term uptrend tend to snap back within 1-3 days.

Entry (long only):
  - Near market close (OSB_ENTRY_HOUR:OSB_ENTRY_MINUTE ET)
  - RSI(2) < OSB_RSI_ENTRY (default 25)
  - Close > 200-day SMA

Exit:
  - RSI(2) >= OSB_RSI_EXIT (default 55)  — checked near close each day
  - Held for OSB_MAX_HOLD_DAYS trading days (default 2)
  - 5% hard stop-loss (safety net)

Position size: OSB_POSITION_PCT of portfolio (default 30%).
Holds overnight (allow_overnight = True).
"""
from collections import deque
from datetime import date
from decimal import Decimal
from typing import Optional

import pytz

from config import config
from core.models import Bar, OpenPosition, Signal

ET = pytz.timezone("America/New_York")


class OversoldBounceStrategy:
    name = "oversold_bounce"
    SYMBOL = "SPY"
    allow_overnight = True

    def __init__(self, daily_closes: list[float] | None = None) -> None:
        # Historical daily closes — can be pre-loaded for backtesting
        self._daily_closes: list[float] = list(daily_closes) if daily_closes else []
        self._session_date: Optional[date] = None
        self._last_close: float = 0.0
        self._trade_taken: bool = False
        self._session_dates: list[date] = []

    # ------------------------------------------------------------------
    # Internal state update (called from both on_bars and check_exit)
    # ------------------------------------------------------------------

    def _update_state(self, bar: Bar) -> None:
        et_time = bar.timestamp.astimezone(ET)
        current_date = et_time.date()

        if self._session_date != current_date:
            # New session — record previous session's close as a daily close
            if self._session_date is not None and self._last_close > 0:
                self._daily_closes.append(self._last_close)
            self._session_date = current_date
            self._session_dates.append(current_date)
            self._trade_taken = False

        self._last_close = float(bar.close)

    # ------------------------------------------------------------------
    # RSI and SMA
    # ------------------------------------------------------------------

    def _rsi(self, current_close: float) -> Optional[float]:
        """Compute RSI over the configured period using settled daily closes + today's proxy."""
        closes = self._daily_closes + [current_close]
        period = config.OSB_RSI_PERIOD
        if len(closes) < period + 1:
            return None

        recent = closes[-(period + 1):]
        changes = [recent[i] - recent[i - 1] for i in range(1, len(recent))]

        gains = sum(c for c in changes if c > 0)
        losses = sum(-c for c in changes if c < 0)

        avg_gain = gains / period
        avg_loss = losses / period

        if avg_loss == 0:
            return 100.0 if avg_gain > 0 else 50.0

        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    def _sma(self, period: int) -> Optional[float]:
        """Simple moving average of daily closes."""
        if len(self._daily_closes) < period:
            return None
        return sum(self._daily_closes[-period:]) / period

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------

    def on_bars(
        self,
        bars: dict[str, Bar],
        open_position: Optional[OpenPosition],
    ) -> Optional[Signal]:
        bar = bars.get(self.SYMBOL)
        if bar is None:
            return None

        self._update_state(bar)

        if open_position is not None or self._trade_taken:
            return None

        et_time = bar.timestamp.astimezone(ET)

        # Only check near market close
        if not (et_time.hour == config.OSB_ENTRY_HOUR and et_time.minute == config.OSB_ENTRY_MINUTE):
            return None

        close = float(bar.close)

        # Need enough data for 200-day MA
        ma = self._sma(config.OSB_MA_PERIOD)
        if ma is None:
            return None

        # Must be in uptrend
        if close <= ma:
            return None

        # RSI check
        rsi = self._rsi(close)
        if rsi is None or rsi >= config.OSB_RSI_ENTRY:
            return None

        # Long entry signal
        self._trade_taken = True
        stop_loss = close * 0.95   # 5% safety stop
        take_profit = close * 1.05  # not primary exit — RSI/time exits dominate

        return Signal(
            symbol=self.SYMBOL,
            direction="long",
            strength=1.0,
            strategy=self.name,
            entry_price=bar.close,
            stop_loss=Decimal(str(round(stop_loss, 4))),
            take_profit=Decimal(str(round(take_profit, 4))),
            timestamp=bar.timestamp,
            metadata={
                "rsi": round(rsi, 2),
                "sma_200": round(ma, 4),
                "position_pct": config.OSB_POSITION_PCT,
            },
        )

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def check_exit(
        self,
        bars: dict[str, Bar],
        pos: OpenPosition,
    ) -> Optional[str]:
        bar = bars.get(self.SYMBOL)
        if bar is None:
            return None

        self._update_state(bar)

        close = float(bar.close)

        # Hard stop — check every bar
        if close <= float(pos.stop_loss):
            return "stop_loss"

        et_time = bar.timestamp.astimezone(ET)

        # Time-based and RSI exits — check near close each day
        if et_time.hour == config.OSB_ENTRY_HOUR and et_time.minute == config.OSB_ENTRY_MINUTE:
            # Count trading days held
            entry_date = pos.opened_at.astimezone(ET).date()
            days_held = sum(1 for d in self._session_dates if d > entry_date)

            if days_held >= config.OSB_MAX_HOLD_DAYS:
                return f"max_hold ({config.OSB_MAX_HOLD_DAYS} days)"

            rsi = self._rsi(close)
            if rsi is not None and rsi >= config.OSB_RSI_EXIT:
                return f"rsi_exit (RSI={rsi:.1f})"

        return None
