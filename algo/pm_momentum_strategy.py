"""
PM Momentum Strategy
---------------------
The first 30 minutes of trading (9:30-10:00 ET) predict the last 30-45
minutes. When SPY makes a material morning move, the same direction tends to
continue into the close driven by two structural forces:

  1. Levered / inverse ETFs (UPRO, SQQQ, etc.) must rebalance daily at 4 PM
     in the direction of the day's move — creating persistent late-day demand.
  2. Options dealers who are short gamma amplify the afternoon move as they
     delta-hedge into the close.

Documented in Da, Gurun, Li & Warachka (Journal of Financial Economics, 2021)
across 60+ futures and equity instruments with t-stat ≈ 3.5-4.0.

Mechanism:
  morning_move = (close_at_10:00 AM - session_open) / session_open

  morning_move >  PMM_MIN_MOVE_PCT → LONG  at 3:00 PM
  morning_move < -PMM_MIN_MOVE_PCT → SHORT at 3:00 PM

Entry: the 3:00 PM ET bar close (accept :00 or :01 for IEX timing tolerance).
Stop:   session open price (complete reversal of morning move).
Target: entry ± |morning_move| x PMM_TARGET_MULT x entry.
Time exit: PMM_EXIT_HOUR:PMM_EXIT_MINUTE ET (default 15:45).

20-session trend filter: skip longs in downtrend, shorts in uptrend.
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


class PMmomentumStrategy:
    name = "pm_momentum"
    SYMBOL = "SPY"

    def __init__(self) -> None:
        self._session_date: Optional[date] = None
        self._session_open: Optional[Decimal] = None
        self._morning_close: Optional[Decimal] = None   # latched at 10:00 AM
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

        session = bar.timestamp.astimezone(ET).date()
        et_time = bar.timestamp.astimezone(ET)

        # Session rollover
        if self._session_date != session:
            self._session_date = session
            self._session_open = bar.open
            self._morning_close = None
            self._trade_taken = False
            self._session_opens.append(float(bar.open))

        # Latch the 10:00 AM close as the morning move reference
        if et_time.hour == 10 and et_time.minute == 0:
            self._morning_close = bar.close
            return None   # never trade at 10 AM — just record

        if open_position is not None or self._trade_taken:
            return None

        # Entry: exactly the 3:00 PM bar (accept :01 for IEX timing tolerance)
        if not (
            et_time.hour == config.PMM_ENTRY_HOUR
            and et_time.minute in (config.PMM_ENTRY_MINUTE, config.PMM_ENTRY_MINUTE + 1)
        ):
            return None

        if self._session_open is None or self._morning_close is None:
            return None   # missed the 10 AM bar (e.g. bot restart mid-session)

        sess_open = float(self._session_open)
        morn_close = float(self._morning_close)
        morning_move = (morn_close - sess_open) / sess_open

        if abs(morning_move) < config.PMM_MIN_MOVE_PCT:
            return None   # morning move too small — no clear momentum
        if abs(morning_move) > config.PMM_MAX_MOVE_PCT:
            return None   # morning move too large — likely exhausted

        close = float(bar.close)

        # --- 20-session trend filter ---
        if len(self._session_opens) > _TREND_LOOKBACK:
            open_n_ago = self._session_opens[0]
            current_open = self._session_opens[-1]
            if morning_move > 0 and current_open < open_n_ago:
                return None   # skip long in downtrend
            if morning_move < 0 and current_open > open_n_ago:
                return None   # skip short in uptrend

        target_distance = abs(morning_move) * config.PMM_TARGET_MULT * close

        if morning_move > 0:
            direction = "long"
            raw_stop = sess_open * 0.9995    # just below session open
            raw_target = close + target_distance
        else:
            direction = "short"
            raw_stop = sess_open * 1.0005    # just above session open
            raw_target = close - target_distance

        self._trade_taken = True
        strength = min(abs(morning_move) / config.PMM_MAX_MOVE_PCT, 1.0)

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
                "morning_close": morn_close,
                "morning_move_pct": round(morning_move, 4),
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

        if et_time.hour > config.PMM_EXIT_HOUR or (
            et_time.hour == config.PMM_EXIT_HOUR
            and et_time.minute >= config.PMM_EXIT_MINUTE
        ):
            return f"time_exit ({config.PMM_EXIT_HOUR}:{config.PMM_EXIT_MINUTE:02d} ET)"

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
