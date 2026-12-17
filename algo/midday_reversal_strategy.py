"""
Midday Reversal Strategy
-------------------------
During the low-volume midday window (MDR_WINDOW_START_HOUR–MDR_WINDOW_END_HOUR ET),
intraday momentum tends to exhaust and price reverts toward the session open.

20-session trend filter keeps the trade in the direction most likely to succeed:
  Downtrend (open < 20-session-ago open):
    Only SHORT — fade midday highs (upside exhaustion in a downtrend)
  Uptrend (open > 20-session-ago open):
    Only LONG  — fade midday lows (downside exhaustion in an uptrend)
  No trend data (< 20 sessions): trade both directions.

Stop:   MDR_STOP_PCT beyond the new extreme.
Target: session open price (full mean reversion).
Time exit: MDR_EXIT_HOUR ET (default 15:00).

One trade per session.
"""
from collections import deque
from datetime import date
from decimal import Decimal
from typing import Optional

import pytz

from config import config
from core.models import Bar, OpenPosition, Signal

ET = pytz.timezone("America/New_York")

_TREND_LOOKBACK = 20


class MidDayReversalStrategy:
    name = "midday_reversal"
    SYMBOL = "SPY"

    def __init__(self) -> None:
        self._session_date: Optional[date] = None
        self._session_open: Optional[Decimal] = None
        self._session_high: Optional[Decimal] = None
        self._session_low: Optional[Decimal] = None
        self._trade_taken: bool = False
        self._session_opens: deque[float] = deque(maxlen=_TREND_LOOKBACK + 1)

    def on_bars(
        self,
        bars: dict[str, Bar],
        open_position: Optional[OpenPosition],
    ) -> Optional[Signal]:
        bar = bars.get(self.SYMBOL)
        if bar is None:
            return None

        session = bar.timestamp.astimezone(ET).date()   # ET date — avoids UTC rollover at ~19:00 ET
        if self._session_date != session:
            self._session_date = session
            self._session_open = bar.open
            self._session_high = bar.high
            self._session_low = bar.low
            self._trade_taken = False
            self._session_opens.append(float(bar.open))

        # Always update intraday extremes
        if self._session_high is None or bar.high > self._session_high:
            self._session_high = bar.high
        if self._session_low is None or bar.low < self._session_low:
            self._session_low = bar.low

        if open_position is not None or self._trade_taken:
            return None

        et_time = bar.timestamp.astimezone(ET)

        # Entry window: configurable midday slice
        start_h = config.MDR_WINDOW_START_HOUR
        end_h = config.MDR_WINDOW_END_HOUR
        in_window = start_h <= et_time.hour < end_h
        if not in_window:
            return None

        if self._session_open is None:
            return None

        sess_open = float(self._session_open)
        close = float(bar.close)
        move_from_open = (close - sess_open) / sess_open

        # Strong trend day filter: if the session high or low is >2.5% from
        # the open, the day has directional conviction — skip MDR entirely
        high_move = (float(self._session_high) - sess_open) / sess_open
        low_move = (sess_open - float(self._session_low)) / sess_open
        if max(high_move, low_move) > config.MDR_TREND_DAY_PCT:
            return None

        if abs(move_from_open) < config.MDR_MIN_EXTREME_PCT:
            return None
        if abs(move_from_open) > config.MDR_MAX_EXTREME_PCT:
            return None

        # Detect new session extreme at this bar
        is_new_high = bar.high >= self._session_high and move_from_open > 0
        is_new_low = bar.low <= self._session_low and move_from_open < 0

        if not is_new_high and not is_new_low:
            return None

        # --- 20-session trend filter ---
        if len(self._session_opens) > _TREND_LOOKBACK:
            open_n_ago = self._session_opens[0]
            current_open = self._session_opens[-1]
            in_downtrend = current_open < open_n_ago
            in_uptrend = current_open > open_n_ago
            # Downtrend: only short (fade midday highs); Uptrend: only long (fade midday lows)
            if is_new_high and in_uptrend:
                return None   # don't short in an uptrend
            if is_new_low and in_downtrend:
                return None   # don't long in a downtrend

        if is_new_high:
            direction = "short"
            raw_stop = close * (1.0 + config.MDR_STOP_PCT)
            raw_target = close + (sess_open - close) * config.MDR_TARGET_FRACTION
        else:
            direction = "long"
            raw_stop = close * (1.0 - config.MDR_STOP_PCT)
            raw_target = close + (sess_open - close) * config.MDR_TARGET_FRACTION

        self._trade_taken = True
        strength = min(abs(move_from_open) / config.MDR_MAX_EXTREME_PCT, 1.0)

        return Signal(
            symbol=self.SYMBOL,
            direction=direction,
            strength=round(strength, 3),
            strategy=self.name,
            entry_price=bar.close,
            stop_loss=Decimal(str(round(raw_stop, 4))),
            take_profit=Decimal(str(round(raw_target, 4))),
            timestamp=bar.timestamp,
            metadata={
                "session_open": sess_open,
                "move_from_open_pct": round(move_from_open, 4),
                "session_high": float(self._session_high),
                "session_low": float(self._session_low),
            },
        )

    def check_exit(
        self,
        bars: dict[str, Bar],
        pos: OpenPosition,
    ) -> Optional[str]:
        bar = bars.get(self.SYMBOL)
        if bar is None:
            return None

        et_time = bar.timestamp.astimezone(ET)

        if et_time.hour >= config.MDR_EXIT_HOUR:
            return f"time_exit ({config.MDR_EXIT_HOUR}:00 ET)"

        close = float(bar.close)

        if pos.direction == "long":
            if close <= float(pos.stop_loss):
                return "stop_loss"
            if close >= float(pos.take_profit):
                return "take_profit"
        else:
            if close >= float(pos.stop_loss):
                return "stop_loss"
            if close <= float(pos.take_profit):
                return "take_profit"

        return None
