"""
VWAP Adaptive Trend Following Strategy (ATF)
---------------------------------------------
Complements the VWAP Reversion strategy by trading *with* sustained
institutional flow instead of fading it.

When VWAP's slope (rate of change over N bars) is persistently positive
or negative, and price is on the trending side of VWAP without being
overextended, enter in the trend direction.

Mechanism:
  VWAP       = cumulative session VWAP (typical_price * volume)
  std_dev    = rolling 20-bar standard deviation of closes
  sigma      = (close - VWAP) / rolling_std_dev
  vwap_slope = (VWAP_now - VWAP_{N bars ago}) / VWAP_{N bars ago}

  LONG  if: vwap_slope > threshold for M+ bars  AND  0 < sigma < max_sigma
  SHORT if: vwap_slope < -threshold for M+ bars AND  -max_sigma < sigma < 0

Exit: VWAP-anchored trailing stop that moves with the trend.
      Exhaustion take-profit if sigma exceeds exhaustion threshold.
      Time exit at ATF_EXIT_HOUR:ATF_EXIT_MINUTE.

Filters:
  - Min VWAP_MIN_BARS bars before trading
  - Time-of-day: 10:30-14:30 (needs slope history)
  - Max trades per session with cooldown
"""
import math
from collections import deque
from datetime import date, datetime
from decimal import Decimal
from typing import Optional

import pytz

from config import config
from core.models import Bar, OpenPosition, Signal
from core.state import state

ET = pytz.timezone("America/New_York")


class VWAPTrendStrategy:
    name = "vwap_trend"
    SYMBOL = "SPY"

    def __init__(
        self,
        slope_lookback: int = None,
        slope_threshold: float = None,
        min_consistent_bars: int = None,
        max_sigma: float = None,
        stop_sigma: float = None,
        exhaustion_sigma: float = None,
        max_trades: int = None,
        cooldown_bars: int = None,
        entry_start_hour: int = None,
        entry_start_minute: int = None,
        entry_cutoff_hour: int = None,
        entry_cutoff_minute: int = None,
        exit_hour: int = None,
        exit_minute: int = None,
    ) -> None:
        # Parameters — fall back to config, then to sensible defaults
        self.slope_lookback = slope_lookback or getattr(config, "ATF_SLOPE_LOOKBACK", 30)
        self.slope_threshold = slope_threshold or getattr(config, "ATF_SLOPE_THRESHOLD", 0.0003)
        self.min_consistent_bars = min_consistent_bars or getattr(config, "ATF_MIN_CONSISTENT_BARS", 20)
        self.max_sigma = max_sigma or getattr(config, "ATF_MAX_SIGMA", 1.2)
        self.stop_sigma = stop_sigma or getattr(config, "ATF_STOP_SIGMA", 1.0)
        self.exhaustion_sigma = exhaustion_sigma or getattr(config, "ATF_EXHAUSTION_SIGMA", 2.5)
        self.max_trades = max_trades if max_trades is not None else getattr(config, "ATF_MAX_TRADES", 2)
        self.cooldown_bars = cooldown_bars or getattr(config, "ATF_COOLDOWN_BARS", 20)
        self.entry_start_hour = entry_start_hour if entry_start_hour is not None else getattr(config, "ATF_ENTRY_START_HOUR", 10)
        self.entry_start_minute = entry_start_minute if entry_start_minute is not None else getattr(config, "ATF_ENTRY_START_MINUTE", 30)
        self.entry_cutoff_hour = entry_cutoff_hour if entry_cutoff_hour is not None else getattr(config, "ATF_ENTRY_CUTOFF_HOUR", 14)
        self.entry_cutoff_minute = entry_cutoff_minute if entry_cutoff_minute is not None else getattr(config, "ATF_ENTRY_CUTOFF_MINUTE", 30)
        self.exit_hour = exit_hour if exit_hour is not None else getattr(config, "ATF_EXIT_HOUR", 15)
        self.exit_minute = exit_minute if exit_minute is not None else getattr(config, "ATF_EXIT_MINUTE", 30)

        # Session state
        self._session_date: Optional[date] = None
        self._bar_count: int = 0
        self._cum_volume: float = 0.0
        self._cum_tp_vol: float = 0.0
        self._recent_closes: deque[float] = deque(maxlen=config.VWAP_ROLLING_WINDOW)
        self._vwap_history: deque[float] = deque(maxlen=max(self.slope_lookback + 1, 50))
        self._slope_sign_streak: int = 0  # positive = consecutive positive slopes, negative = consecutive negative
        self._trades_this_session: int = 0
        self._last_entry_bar: int = -999

        # Trailing stop state (updated during check_exit)
        self._trailing_stop: float = 0.0
        self._current_vwap: float = 0.0
        self._current_std_dev: float = 0.0

        # Idempotency guard: track the last bar timestamp that was ingested so
        # the same bar is never double-counted when both on_bars and check_exit
        # run on the same tick.
        self._last_ingested_ts: Optional[datetime] = None

    def _rolling_std_dev(self) -> float:
        if len(self._recent_closes) < config.VWAP_ROLLING_WINDOW:
            return 0.0
        mean = sum(self._recent_closes) / len(self._recent_closes)
        var = sum((c - mean) ** 2 for c in self._recent_closes) / len(self._recent_closes)
        return math.sqrt(var)

    def _compute_slope(self) -> float:
        """VWAP slope as percentage change over slope_lookback bars."""
        if len(self._vwap_history) <= self.slope_lookback:
            return 0.0
        current_vwap = self._vwap_history[-1]
        past_vwap = self._vwap_history[-(self.slope_lookback + 1)]
        if past_vwap == 0:
            return 0.0
        return (current_vwap - past_vwap) / past_vwap

    def _ingest_bar(self, bar: Bar, et_time) -> bool:
        """
        Accumulate VWAP/std_dev state for this bar.  Returns True if the bar
        was actually ingested, False if it was already seen (idempotent guard).
        """
        if self._last_ingested_ts == bar.timestamp:
            return False   # already ingested this tick — skip

        is_regular = (et_time.hour, et_time.minute) >= (9, 30)
        if is_regular:
            close = float(bar.close)
            tp = (float(bar.high) + float(bar.low) + close) / 3.0
            vol = float(bar.volume) if bar.volume > 0 else 1.0
            self._cum_volume += vol
            self._cum_tp_vol += tp * vol
            self._bar_count += 1
            self._recent_closes.append(close)

            vwap = self._cum_tp_vol / self._cum_volume if self._cum_volume > 0 else 0.0
            self._current_vwap = vwap
            self._vwap_history.append(vwap)
        else:
            vwap = self._cum_tp_vol / self._cum_volume if self._cum_volume > 0 else 0.0
            self._current_vwap = vwap

        self._current_std_dev = self._rolling_std_dev()
        self._last_ingested_ts = bar.timestamp
        return True

    def on_bars(
        self,
        bars: dict[str, Bar],
        open_position: Optional[OpenPosition],
    ) -> Optional[Signal]:
        bar = bars.get(self.SYMBOL)
        if bar is None:
            return None

        et_time = bar.timestamp.astimezone(ET)
        session = bar.timestamp.astimezone(ET).date()

        # Session rollover
        if self._session_date != session:
            self._session_date = session
            self._bar_count = 0
            self._cum_volume = 0.0
            self._cum_tp_vol = 0.0
            self._vwap_history.clear()
            self._slope_sign_streak = 0
            self._trades_this_session = 0
            self._last_entry_bar = -999
            self._recent_closes.clear()
            self._trailing_stop = 0.0
            self._last_ingested_ts = None

        # Ingest bar (idempotent — skips if check_exit already consumed this ts)
        self._ingest_bar(bar, et_time)

        close = float(bar.close)
        vwap = self._current_vwap
        std_dev = self._current_std_dev

        sigma = (close - vwap) / std_dev if std_dev > 0 else 0.0

        # Track slope sign streak
        slope = self._compute_slope()
        if slope > self.slope_threshold:
            self._slope_sign_streak = max(self._slope_sign_streak, 0) + 1
        elif slope < -self.slope_threshold:
            self._slope_sign_streak = min(self._slope_sign_streak, 0) - 1
        else:
            self._slope_sign_streak = 0

        # --- Gate checks ---
        if open_position is not None or self._trades_this_session >= self.max_trades:
            return None

        if self._bar_count < config.VWAP_MIN_BARS:
            return None

        if std_dev == 0:
            return None

        # Time-of-day window
        hour, minute = et_time.hour, et_time.minute
        after_start = (hour, minute) >= (self.entry_start_hour, self.entry_start_minute)
        before_cutoff = (hour, minute) <= (self.entry_cutoff_hour, self.entry_cutoff_minute)
        if not (after_start and before_cutoff):
            return None

        # Cooldown
        if self._bar_count - self._last_entry_bar < self.cooldown_bars:
            return None

        # Need enough slope history
        if len(self._vwap_history) <= self.slope_lookback:
            return None

        # --- Signal logic ---
        # Adjust entry params based on market regime
        regime = state.regime
        if regime in ("bearish", "crisis"):
            # Bearish: catch downtrends faster, allow wider short entries
            long_min_bars = self.min_consistent_bars
            short_min_bars = max(self.min_consistent_bars - 5, 10)  # faster short entry
            long_max_sigma = self.max_sigma * 0.8                    # tighter long filter
            short_max_sigma = self.max_sigma * 1.25                  # wider short allowance
        elif regime == "bullish":
            long_min_bars = max(self.min_consistent_bars - 5, 10)
            short_min_bars = self.min_consistent_bars
            long_max_sigma = self.max_sigma * 1.25
            short_max_sigma = self.max_sigma * 0.8
        else:
            long_min_bars = self.min_consistent_bars
            short_min_bars = self.min_consistent_bars
            long_max_sigma = self.max_sigma
            short_max_sigma = self.max_sigma

        # Long: sustained positive slope + price above VWAP but not overextended
        if (
            self._slope_sign_streak >= long_min_bars
            and 0 < sigma < long_max_sigma
        ):
            direction = "long"
            raw_stop = vwap - self.stop_sigma * std_dev
            raw_target = close + self.exhaustion_sigma * std_dev  # ride until exhaustion
        # Short: sustained negative slope + price below VWAP but not overextended
        elif (
            self._slope_sign_streak <= -short_min_bars
            and -short_max_sigma < sigma < 0
        ):
            direction = "short"
            raw_stop = vwap + self.stop_sigma * std_dev
            raw_target = close - self.exhaustion_sigma * std_dev
        else:
            return None

        self._trades_this_session += 1
        self._last_entry_bar = self._bar_count
        self._trailing_stop = raw_stop

        strength = min(abs(slope) / (self.slope_threshold * 3.0), 1.0)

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
                "vwap": round(vwap, 4),
                "std_dev": round(std_dev, 4),
                "sigma": round(sigma, 3),
                "slope": round(slope, 6),
                "slope_streak": self._slope_sign_streak,
                "bar_count": self._bar_count,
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
        close = float(bar.close)

        # Ingest bar into VWAP state (idempotent — skips if on_bars already consumed this ts)
        session = bar.timestamp.astimezone(ET).date()
        if self._session_date != session:
            # Shouldn't happen mid-position, but be safe
            return "session_rollover"

        self._ingest_bar(bar, et_time)

        vwap = self._current_vwap
        std_dev = self._current_std_dev
        sigma = (close - vwap) / std_dev if std_dev > 0 else 0.0

        # Time exit
        if et_time.hour > self.exit_hour or (
            et_time.hour == self.exit_hour and et_time.minute >= self.exit_minute
        ):
            return f"time_exit ({self.exit_hour}:{self.exit_minute:02d} ET)"

        # Exhaustion exit — trend overextended
        if pos.direction == "long" and sigma >= self.exhaustion_sigma:
            return "exhaustion_exit"
        if pos.direction == "short" and sigma <= -self.exhaustion_sigma:
            return "exhaustion_exit"

        # Update trailing stop (VWAP-anchored, ratchets in profitable direction)
        if std_dev > 0:
            if pos.direction == "long":
                new_stop = vwap - self.stop_sigma * std_dev
                self._trailing_stop = max(self._trailing_stop, new_stop)
                if close <= self._trailing_stop:
                    return "trailing_stop"
            else:
                # Unseeded (0.0 from __init__/session reset) would make min() stick at 0
                # and instantly stop out — seed from the position's entry stop instead.
                if self._trailing_stop <= 0.0:
                    self._trailing_stop = float(pos.stop_loss)
                new_stop = vwap + self.stop_sigma * std_dev
                self._trailing_stop = min(self._trailing_stop, new_stop)
                if close >= self._trailing_stop:
                    return "trailing_stop"

        return None
