"""
10am Momentum Strategy
-----------------------
After 30 minutes of price discovery (9:30–10:00 ET), the morning move often
continues through the middle of the session. If SPY has moved materially from
the open by 10:00 AM, we enter in the direction of that move.

Mechanism:
  morning_move = (close_at_10am - session_open) / session_open

  morning_move >  MOM_MIN_MOVE_PCT → LONG  (upside momentum continues)
  morning_move < -MOM_MIN_MOVE_PCT → SHORT (downside momentum continues)
  |morning_move| > MOM_MAX_MOVE_PCT → skip  (likely exhausted or macro shock)

Entry: the 10:00 AM bar close.
Stop:   session open price (if trend fully reverses, the move is over).
Target: entry ± 2x morning move (2:1 R/R).
Time exit: MOM_EXIT_HOUR ET (default 15:00), or next morning at MOM_OVERNIGHT_EXIT_HOUR if
           MOM_ALLOW_OVERNIGHT is enabled.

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


class MomentumStrategy:
    name = "momentum"
    SYMBOL = "SPY"
    allow_overnight = True

    def __init__(self) -> None:
        self._session_date: Optional[date] = None
        self._session_open: Optional[Decimal] = None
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
            self._session_open = bar.open   # first bar's open = session open
            self._trade_taken = False
            self._session_opens.append(float(bar.open))

        if open_position is not None or self._trade_taken:
            return None

        et_time = bar.timestamp.astimezone(ET)

        # Signal only on the 10:00 AM bar
        if not (et_time.hour == 10 and et_time.minute == 0):
            return None

        if self._session_open is None:
            return None

        morning_move = (float(bar.close) - float(self._session_open)) / float(self._session_open)

        if abs(morning_move) < config.MOM_MIN_MOVE_PCT:
            return None   # move too small — no clear momentum
        if abs(morning_move) > config.MOM_MAX_MOVE_PCT:
            return None   # move too large — likely exhausted or macro-driven

        sess_open = float(self._session_open)
        close = float(bar.close)
        target_distance = abs(morning_move) * 2 * close   # 2x morning move

        if morning_move > 0:
            direction = "long"
            raw_stop = sess_open * 0.9995   # just below session open
            raw_target = close + target_distance
        else:
            direction = "short"
            raw_stop = sess_open * 1.0005   # just above session open
            raw_target = close - target_distance

        # --- 20-session trend filter ---
        if len(self._session_opens) > _TREND_LOOKBACK:
            open_n_ago = self._session_opens[0]
            current_open = self._session_opens[-1]
            if morning_move > 0 and current_open < open_n_ago:
                return None   # long signal in downtrend — skip
            if morning_move < 0 and current_open > open_n_ago:
                return None   # short signal in uptrend — skip

        self._trade_taken = True
        strength = min(abs(morning_move) / config.MOM_MAX_MOVE_PCT, 1.0)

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

        if config.MOM_ALLOW_OVERNIGHT:
            entry_date = pos.opened_at.astimezone(ET).date()
            if et_time.date() > entry_date:
                # Overnight hold: exit at 10 AM next session
                if et_time.hour >= config.MOM_OVERNIGHT_EXIT_HOUR:
                    return f"overnight_exit ({config.MOM_OVERNIGHT_EXIT_HOUR}:00 ET)"
            # No intraday time exit — let the position run to next morning
        else:
            if et_time.hour >= config.MOM_EXIT_HOUR:
                return f"time_exit ({config.MOM_EXIT_HOUR}:00 ET)"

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
