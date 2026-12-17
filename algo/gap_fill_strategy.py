"""
Gap Fill Strategy
-----------------
SPY tends to fill opening gaps within the first half of the session. When the
open is materially higher or lower than yesterday's close, the price often
reverts toward that close before noon.

Mechanism:
  gap_pct = (today_9:30_open - prev_session_close) / prev_session_close
  gap_pct >  GAP_MIN_PCT  → short (gap-up, expect fill downward)
  gap_pct < -GAP_MIN_PCT  → long  (gap-down, expect fill upward)
  |gap_pct| > GAP_MAX_PCT → skip  (too large, likely macro driven)

Entry: the 9:30 ET bar (first regular-session bar).
Target: price returns to prev_session_close (gap fills).
Stop:   gap extends by GAP_STOP_MULT x initial gap size.
Time exit: GAP_EXIT_HOUR ET (default noon) — gap didn't fill, exit anyway.

NOTE: Alpaca IEX feed includes pre-market bars from 8:00 ET. Session detection
uses the ET date; prev_close is the last regular-session (≤16:00 ET) close from
the prior trading day — pre-market/overnight bars do NOT update it.

One trade per session.
"""
import logging
from datetime import date
from decimal import Decimal
from typing import Optional

import pytz

from config import config
from core.models import Bar, OpenPosition, Signal

ET = pytz.timezone("America/New_York")
_REGULAR_CLOSE_HOUR = 16   # 16:00 ET = regular-session close

logger = logging.getLogger(__name__)


class GapFillStrategy:
    name = "gap_fill"
    SYMBOL = "SPY"

    def __init__(self) -> None:
        self._session_date: Optional[date] = None
        self._prev_close: Optional[Decimal] = None          # last regular-session close of PREVIOUS session
        self._last_regular_close: Optional[Decimal] = None  # most recent regular-session close (≤16:00 ET)
        self._gap_evaluated: bool = False                   # True once 9:30 check is done
        self._trade_taken: bool = False

    def on_bars(
        self,
        bars: dict[str, Bar],
        open_position: Optional[OpenPosition],
    ) -> Optional[Signal]:
        bar = bars.get(self.SYMBOL)
        if bar is None:
            return None

        et_time = bar.timestamp.astimezone(ET)
        session = et_time.date()   # always use ET date

        # Session rollover — promote last regular-session close to prev_close
        if self._session_date != session:
            self._prev_close = self._last_regular_close   # yesterday's regular-session close
            self._session_date = session
            self._trade_taken = False
            self._gap_evaluated = False

        # Only track closes from regular-session bars (09:30–16:00 ET) so we
        # don't accidentally use a pre-market or post-market price as prev_close.
        is_regular_session = (et_time.hour, et_time.minute) >= (9, 30) and et_time.hour < _REGULAR_CLOSE_HOUR
        if is_regular_session:
            self._last_regular_close = bar.close

        if open_position is not None or self._trade_taken:
            return None

        # Already evaluated gap for today
        if self._gap_evaluated:
            return None

        # Only fire on the 9:30 bar (accept :30 or :31 as IEX can be off by a minute)
        if not (et_time.hour == 9 and et_time.minute in (30, 31)):
            return None

        self._gap_evaluated = True   # don't re-check even if this bar doesn't trade

        if self._prev_close is None:
            return None   # first session ever, no reference price

        gap_pct = (float(bar.open) - float(self._prev_close)) / float(self._prev_close)
        logger.debug(
            "gap_fill: %s  prev_close=%.4f  open=%.4f  gap_pct=%.4f  min=%.3f  max=%.3f",
            et_time, float(self._prev_close), float(bar.open), gap_pct,
            config.GAP_MIN_PCT, config.GAP_MAX_PCT,
        )

        if abs(gap_pct) < config.GAP_MIN_PCT:
            return None   # gap too small
        if abs(gap_pct) > config.GAP_MAX_PCT:
            return None   # gap too large — macro risk

        if gap_pct > 0:
            direction = "short"
            # First-bar confirmation: gap-up must show at least one tick of reversal
            if float(bar.close) > float(bar.open):
                return None   # 9:30 bar closed higher — gap extending, not filling
            raw_stop = float(bar.open) * (1.0 + abs(gap_pct) * config.GAP_STOP_MULT)
            target = float(self._prev_close)
        else:
            direction = "long"
            # First-bar confirmation: gap-down must show at least one tick of reversal
            if float(bar.close) < float(bar.open):
                return None   # 9:30 bar closed lower — gap extending, not filling
            raw_stop = float(bar.open) * (1.0 - abs(gap_pct) * config.GAP_STOP_MULT)
            target = float(self._prev_close)

        self._trade_taken = True
        strength = min(abs(gap_pct) / config.GAP_MAX_PCT, 1.0)

        return Signal(
            symbol=self.SYMBOL,
            direction=direction,
            strength=round(strength, 3),
            strategy=self.name,
            entry_price=bar.close,
            stop_loss=Decimal(str(round(raw_stop, 4))),
            take_profit=Decimal(str(round(target, 4))),
            timestamp=bar.timestamp,
            metadata={
                "prev_close": float(self._prev_close),
                "open": float(bar.open),
                "gap_pct": round(gap_pct, 4),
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

        if et_time.hour >= config.GAP_EXIT_HOUR:
            return f"time_exit ({config.GAP_EXIT_HOUR}:00 ET)"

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
