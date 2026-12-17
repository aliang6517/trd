"""
RiskService — validates algo signals before execution.

Checks: kill switch, market hours, existing open position, daily loss limit,
market regime (sentiment-based position sizing and crisis long blocking).
Computes share qty from position size % of cash and attaches to signal metadata.
"""
import logging
from datetime import datetime, time
from decimal import Decimal
from typing import Optional

import pytz

from config import config
from core.event_bus import EventBus, Topics
from core.models import Signal
from core.state import SharedState
from services.portfolio_service import equity

logger = logging.getLogger(__name__)

ET = pytz.timezone("America/New_York")
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)


class RiskService:
    def __init__(self, state: SharedState, bus: EventBus) -> None:
        self._state = state
        self._bus = bus   # used for kill-switch broadcast

    def check_signal(self, signal: Signal) -> tuple[bool, Signal | str]:
        """
        Returns (True, signal_with_qty) if the signal passes all checks,
        or (False, reason_string) if rejected.
        """
        reason = self._reject_reason(signal)
        if reason:
            return False, reason

        approved = self._attach_qty(signal)
        return True, approved

    # ------------------------------------------------------------------

    def _reject_reason(self, signal: Signal) -> Optional[str]:
        if self._state.killed:
            return "kill switch active"

        if not self._in_market_hours():
            return "outside market hours"

        if self._state.open_position is not None:
            return "position already open"

        portfolio = self._state.portfolio
        # Use mark-to-market equity as the denominator (flat = cash, with position = cash ± mtm)
        # At signal-check time we are always flat (checked above), so equity == cash.
        total_equity = equity(portfolio, None, self._state.open_position)
        if total_equity > 0:
            daily_loss_pct = -portfolio.daily_pnl / total_equity
            if daily_loss_pct >= config.MAX_DAILY_LOSS_PCT:
                logger.error(
                    "Daily loss limit hit (%.2f%%). Triggering kill switch.",
                    float(daily_loss_pct * 100),
                )
                self._state.kill()
                self._bus.publish(Topics.KILL_SWITCH, {"reason": "daily_loss_limit"})
                return "daily loss limit breached"

        # Regime: block longs in crisis mode
        if self._state.regime == "crisis" and signal.direction == "long":
            return "crisis regime — longs blocked"

        return None

    def _attach_qty(self, signal: Signal) -> Signal:
        """Compute share qty: POSITION_SIZE_PCT is the max; strength scales 50–100% of that."""
        override_pct = signal.metadata.get("position_pct")
        if override_pct is not None:
            effective_pct = float(override_pct)
        else:
            effective_pct = float(config.POSITION_SIZE_PCT) * max(signal.strength, 0.5)

        # Apply regime-based position multiplier
        regime_mult = {
            "bullish": config.REGIME_BULLISH_POSITION_MULT,
            "neutral": config.REGIME_NEUTRAL_POSITION_MULT,
            "bearish": config.REGIME_BEARISH_POSITION_MULT,
            "crisis": config.REGIME_CRISIS_POSITION_MULT,
        }.get(self._state.regime, 1.0)
        effective_pct *= regime_mult

        trade_cash = self._state.portfolio.cash * Decimal(str(effective_pct))
        raw_qty = float(trade_cash / signal.entry_price)
        if signal.direction == "short":
            qty = max(int(raw_qty), 1)
        else:
            qty = max(round(raw_qty, 2), 0.01)
        signal.metadata["qty"] = qty
        signal.metadata["effective_pct"] = round(effective_pct, 3)
        signal.metadata["regime"] = self._state.regime
        return signal

    @staticmethod
    def _in_market_hours() -> bool:
        now_et = datetime.now(ET).time()
        return MARKET_OPEN <= now_et < MARKET_CLOSE
