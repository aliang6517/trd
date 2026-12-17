"""
VWAP Mean Reversion Strategy (Optimized)
-----------------------------------------
Session VWAP acts as an intraday "fair value" anchor. Large deviations from
VWAP driven by order-flow bursts tend to revert. We fade the move by entering
when price first crosses a sigma threshold.

Key design: uses a **rolling 20-bar std_dev** instead of cumulative session
std_dev, which grows monotonically and compresses sigma after 10 AM.

Mechanism:
  VWAP    = cumulative session VWAP (typical_price * volume)
  std_dev = rolling 20-bar standard deviation of closes
  sigma   = (close - VWAP) / rolling_std_dev

  sigma crosses above  VWAP_SIGMA_SHORT → SHORT
  sigma crosses below -VWAP_SIGMA       → LONG

Target: full reversion to VWAP (configurable via VWAP_TARGET_REVERSION_PCT).
Stop:   VWAP_STOP_SIGMA * rolling_std_dev beyond entry.

Filters:
  - Min VWAP_MIN_BARS bars (default 30)
  - Time-of-day: 10:00-11:30 and 13:00-15:00 only
  - Entry cutoff: VWAP_ENTRY_CUTOFF (default 15:00)
  - Volatility regime: skip if session std_dev < p10 or > p95 of recent

Up to VWAP_MAX_TRADES per session with VWAP_COOLDOWN_BARS cooldown.
"""
import math
from collections import deque
from datetime import date
from decimal import Decimal
from typing import Optional

import pytz

from config import config
from core.models import Bar, OpenPosition, Signal
from core.state import state

ET = pytz.timezone("America/New_York")


class VWAPReversionStrategy:
    name = "vwap_reversion"
    SYMBOL = "SPY"

    def __init__(self) -> None:
        self._session_date: Optional[date] = None
        self._bar_count: int = 0
        self._cum_volume: float = 0.0
        self._cum_tp_vol: float = 0.0
        self._prev_sigma: float = 0.0
        self._trades_this_session: int = 0
        self._last_entry_bar: int = -999
        self._recent_closes: deque[float] = deque(maxlen=config.VWAP_ROLLING_WINDOW)
        self._session_std_devs: deque[float] = deque(maxlen=20)

    def _rolling_std_dev(self) -> float:
        if len(self._recent_closes) < config.VWAP_ROLLING_WINDOW:
            return 0.0
        mean = sum(self._recent_closes) / len(self._recent_closes)
        var = sum((c - mean) ** 2 for c in self._recent_closes) / len(self._recent_closes)
        return math.sqrt(var)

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
        is_regular = (et_time.hour, et_time.minute) >= (9, 30)

        # Session rollover
        if self._session_date != session:
            self._session_date = session
            self._bar_count = 0
            self._cum_volume = 0.0
            self._cum_tp_vol = 0.0
            self._prev_sigma = 0.0
            self._trades_this_session = 0
            self._last_entry_bar = -999
            self._recent_closes.clear()

        close = float(bar.close)

        # Accumulate VWAP and track closes — regular session only
        if is_regular:
            tp = (float(bar.high) + float(bar.low) + float(bar.close)) / 3.0
            vol = float(bar.volume) if bar.volume > 0 else 1.0
            self._cum_volume += vol
            self._cum_tp_vol += tp * vol
            self._bar_count += 1
            self._recent_closes.append(close)

        # Cumulative session VWAP
        vwap = self._cum_tp_vol / self._cum_volume if self._cum_volume > 0 else 0.0

        # Rolling std_dev
        std_dev = self._rolling_std_dev()

        # Snapshot mid-session std_dev for volatility regime filter
        if self._bar_count == 60:
            self._session_std_devs.append(std_dev)

        sigma = (close - vwap) / std_dev if std_dev > 0 else 0.0

        # --- Gate checks ---
        if open_position is not None or self._trades_this_session >= config.VWAP_MAX_TRADES:
            self._prev_sigma = sigma
            return None

        if self._bar_count < config.VWAP_MIN_BARS:
            self._prev_sigma = sigma
            return None

        # Entry cutoff
        if et_time.hour > config.VWAP_ENTRY_CUTOFF_HOUR or (
            et_time.hour == config.VWAP_ENTRY_CUTOFF_HOUR
            and et_time.minute >= config.VWAP_ENTRY_CUTOFF_MINUTE
        ):
            self._prev_sigma = sigma
            return None

        if std_dev == 0:
            self._prev_sigma = sigma
            return None

        # Reject if already past the stop level (entry sigma must be inside stop sigma)
        if abs(sigma) >= config.VWAP_STOP_SIGMA:
            self._prev_sigma = sigma
            return None

        # Time-of-day filter: only trade 10:00-11:30 and 13:00-15:00
        hour, minute = et_time.hour, et_time.minute
        in_morning_window = (10, 0) <= (hour, minute) <= (11, 30)
        in_afternoon_window = (13, 0) <= (hour, minute) <= (15, 0)
        if not (in_morning_window or in_afternoon_window):
            self._prev_sigma = sigma
            return None

        # Cooldown between trades
        if self._bar_count - self._last_entry_bar < config.VWAP_COOLDOWN_BARS:
            self._prev_sigma = sigma
            return None

        # Thresholds — adjust based on market regime
        regime = state.regime
        if regime == "bearish" or regime == "crisis":
            # Trending/risk-off day — mean reversion is systematically wrong, skip entirely
            self._prev_sigma = sigma
            return None
        elif regime == "bullish":
            # Bullish: default long bias
            long_threshold = config.VWAP_SIGMA           # 1.5
            short_threshold = config.VWAP_SIGMA_SHORT    # 2.0
        else:
            # Neutral: equal thresholds
            avg = (config.VWAP_SIGMA + config.VWAP_SIGMA_SHORT) / 2
            long_threshold = avg
            short_threshold = avg

        # First-cross detection
        is_short_cross = (
            sigma >= short_threshold and self._prev_sigma < short_threshold
        )
        is_long_cross = (
            sigma <= -long_threshold and self._prev_sigma > -long_threshold
        )

        self._prev_sigma = sigma

        if not is_short_cross and not is_long_cross:
            return None

        # Volatility regime filter
        if len(self._session_std_devs) >= 10:
            sorted_devs = sorted(self._session_std_devs)
            p10 = sorted_devs[max(len(sorted_devs) // 10, 0)]
            p95 = sorted_devs[min(int(len(sorted_devs) * 0.95), len(sorted_devs) - 1)]
            if std_dev < p10 or std_dev > p95:
                return None

        # Target: reversion toward VWAP
        reversion_pct = config.VWAP_TARGET_REVERSION_PCT
        if is_short_cross:
            direction = "short"
            raw_stop = close + config.VWAP_STOP_SIGMA * std_dev
            raw_target = close - reversion_pct * (close - vwap)
        else:
            direction = "long"
            raw_stop = close - config.VWAP_STOP_SIGMA * std_dev
            raw_target = close + reversion_pct * (vwap - close)

        self._trades_this_session += 1
        self._last_entry_bar = self._bar_count
        threshold = short_threshold if is_short_cross else long_threshold
        strength = min(abs(sigma) / (threshold * 2.0), 1.0)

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
                "stop_distance": round(config.VWAP_STOP_SIGMA * std_dev, 4),
                "sigma": round(sigma, 3),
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

        if et_time.hour > config.VWAP_EXIT_HOUR or (
            et_time.hour == config.VWAP_EXIT_HOUR
            and et_time.minute >= config.VWAP_EXIT_MINUTE
        ):
            return f"time_exit ({config.VWAP_EXIT_HOUR}:{config.VWAP_EXIT_MINUTE:02d} ET)"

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
