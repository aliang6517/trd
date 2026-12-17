"""
Opening Range Breakout (ORB) Strategy
--------------------------------------
The first ORB_RANGE_MINUTES of trading define the session's opening range.
A breakout above/below that range is traded as a continuation signal.

Refinements over naive ORB:
  1. Gap alignment  — only trade breakouts that align with the opening gap direction.
                      Gap-up open → LONG breakouts only.
                      Gap-down open → SHORT breakouts only.
                      Tiny gap (< ORB_GAP_THRESHOLD_PCT) → trade both directions.
  2. Breakout buffer — close must clear the range edge by ORB_BREAKOUT_BUFFER_PCT
                       before entering, filtering edge-touch false breakouts.
  3. Volume confirmation — breakout bar volume ≥ ORB_VOLUME_MULT x avg range bar
                           volume, ensuring the move has participation behind it.
  4. Better R/R       — target = entry ± ORB_TARGET_MULT x range width (default 2x).
                         Stop = opposite range edge (1x risk). 2:1 R/R means we only
                         need a 34% win rate to be profitable.

Stop:   opposite edge of the opening range.
Target: entry ± ORB_TARGET_MULT x range width.
Time exit: ORB_EXIT_HOUR:ORB_EXIT_MINUTE ET (default 15:45).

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

_TREND_LOOKBACK = 20   # sessions to look back for trend direction


class ORBStrategy:
    name = "orb"
    SYMBOL = "SPY"

    def __init__(self) -> None:
        self._session_date: Optional[date] = None
        self._range_high: Optional[Decimal] = None
        self._range_low: Optional[Decimal] = None
        self._range_volumes: list[int] = []      # bar volumes during range formation
        self._last_close: Optional[Decimal] = None  # previous session close → gap direction
        self._trade_taken: bool = False
        self._trailing_activated: set[str] = set()  # trade_ids where 1:1 has been reached
        self._breakout_bars: int = 0
        self._session_opens: deque[float] = deque(maxlen=_TREND_LOOKBACK + 1)  # ring buffer

    def on_bars(
        self,
        bars: dict[str, Bar],
        open_position: Optional[OpenPosition],
    ) -> Optional[Signal]:
        bar = bars.get(self.SYMBOL)
        if bar is None:
            return None

        session = bar.timestamp.astimezone(ET).date()   # ET date — avoids UTC rollover at ~19:00 ET
        is_new_session = (self._session_date != session)
        prev_close = self._last_close if is_new_session else None

        if is_new_session:
            self._session_date = session
            self._range_high = None
            self._range_low = None
            self._range_volumes = []
            self._trade_taken = False
            self._breakout_bars = 0
            self._session_opens.append(float(bar.open))  # record session open

        self._last_close = bar.close   # always update for next session

        if open_position is not None or self._trade_taken:
            return None

        et_time = bar.timestamp.astimezone(ET)

        # After entry cutoff, never enter new trades
        if et_time.hour > config.ORB_ENTRY_CUTOFF_HOUR or (
            et_time.hour == config.ORB_ENTRY_CUTOFF_HOUR and et_time.minute >= config.ORB_ENTRY_CUTOFF_MINUTE
        ):
            return None

        # During range formation window (9:30 to 9:30+N-1)
        range_end_minute = 30 + config.ORB_RANGE_MINUTES
        if et_time.hour == 9 and et_time.minute < range_end_minute:
            self._expand_range(bar)
            return None

        # Range complete — validate it
        if self._range_high is None or self._range_low is None:
            return None

        r_high = float(self._range_high)
        r_low = float(self._range_low)
        range_pct = (r_high - r_low) / r_low

        if range_pct < config.ORB_MIN_RANGE_PCT:
            return None   # too tight — mean-reverting day, skip
        if range_pct > config.ORB_MAX_RANGE_PCT:
            return None   # too volatile — likely macro event, skip

        # --- Gap alignment filter ---
        gap_bias = None   # None = no bias (trade both), "long" or "short"
        if prev_close is not None:
            gap_pct = (float(bar.open) - float(prev_close)) / float(prev_close)
            if gap_pct > config.ORB_GAP_THRESHOLD_PCT:
                gap_bias = "long"
            elif gap_pct < -config.ORB_GAP_THRESHOLD_PCT:
                gap_bias = "short"

        # --- Check for breakout with buffer ---
        close = float(bar.close)
        buffer = r_low * config.ORB_BREAKOUT_BUFFER_PCT   # absolute buffer

        broke_high = close > (r_high + buffer)
        broke_low = close < (r_low - buffer)

        if broke_high and (gap_bias is None or gap_bias == "long"):
            direction = "long"
        elif broke_low and (gap_bias is None or gap_bias == "short"):
            direction = "short"
        else:
            self._breakout_bars = 0   # price back inside range — reset counter
            return None   # no breakout, or breakout opposes gap bias

        # --- 20-session trend filter: skip longs in downtrend, shorts in uptrend ---
        if len(self._session_opens) > _TREND_LOOKBACK:
            open_n_ago = self._session_opens[0]   # oldest entry in the ring buffer
            current_open = self._session_opens[-1]  # today's session open
            if direction == "long" and current_open < open_n_ago:
                return None   # market lower than 20 sessions ago — skip long
            if direction == "short" and current_open > open_n_ago:
                return None   # market higher than 20 sessions ago — skip short

        # --- Volume confirmation ---
        if self._range_volumes:
            avg_range_vol = sum(self._range_volumes) / len(self._range_volumes)
            if bar.volume < avg_range_vol * config.ORB_VOLUME_MULT:
                return None   # weak-volume breakout — skip

        range_width = r_high - r_low

        if direction == "long":
            stop = Decimal(str(round(r_low, 4)))
            target = Decimal(str(round(close + range_width * config.ORB_TARGET_MULT, 4)))
        else:
            stop = Decimal(str(round(r_high, 4)))
            target = Decimal(str(round(close - range_width * config.ORB_TARGET_MULT, 4)))

        self._trade_taken = True
        strength = min(range_pct / config.ORB_MAX_RANGE_PCT, 1.0)

        return Signal(
            symbol=self.SYMBOL,
            direction=direction,
            strength=round(strength, 3),
            strategy=self.name,
            entry_price=bar.close,
            stop_loss=stop,
            take_profit=target,
            timestamp=bar.timestamp,
            metadata={
                "range_high": r_high,
                "range_low": r_low,
                "range_pct": round(range_pct, 4),
                "gap_bias": gap_bias,
                "breakout_volume": bar.volume,
                "avg_range_volume": round(sum(self._range_volumes) / len(self._range_volumes)) if self._range_volumes else 0,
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

        if et_time.hour > config.ORB_EXIT_HOUR or (
            et_time.hour == config.ORB_EXIT_HOUR and et_time.minute >= config.ORB_EXIT_MINUTE
        ):
            return f"time_exit ({config.ORB_EXIT_HOUR}:{config.ORB_EXIT_MINUTE:02d} ET)"

        close = float(bar.close)
        entry = float(pos.entry_price)
        hard_stop = float(pos.stop_loss)
        target = float(pos.take_profit)
        tid = pos.trade_id

        # Infer range width from target (target = entry ± range_width x ORB_TARGET_MULT)
        if pos.direction == "long":
            range_width = (target - entry) / config.ORB_TARGET_MULT
            # Sticky trailing stop: once 1:1 is reached, breakeven stop stays active
            if close >= entry + range_width:
                self._trailing_activated.add(tid)
            if tid in self._trailing_activated:
                effective_stop = entry + 0.05
            else:
                effective_stop = hard_stop

            if close <= effective_stop:
                self._trailing_activated.discard(tid)
                return "trailing_stop" if effective_stop > hard_stop else "stop_loss"
            if close >= target:
                self._trailing_activated.discard(tid)
                return "take_profit"
        else:
            range_width = (entry - target) / config.ORB_TARGET_MULT
            if close <= entry - range_width:
                self._trailing_activated.add(tid)
            if tid in self._trailing_activated:
                effective_stop = entry - 0.05
            else:
                effective_stop = hard_stop

            if close >= effective_stop:
                self._trailing_activated.discard(tid)
                return "trailing_stop" if effective_stop < hard_stop else "stop_loss"
            if close <= target:
                self._trailing_activated.discard(tid)
                return "take_profit"

        return None

    # ------------------------------------------------------------------

    def _expand_range(self, bar: Bar) -> None:
        if self._range_high is None or bar.high > self._range_high:
            self._range_high = bar.high
        if self._range_low is None or bar.low < self._range_low:
            self._range_low = bar.low
        self._range_volumes.append(bar.volume)
