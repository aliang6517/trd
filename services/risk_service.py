"""
RiskService — validates algo signals before execution.

Checks: kill switch, market hours, one position per strategy, no opposite-direction
position on the same symbol (Alpaca nets per symbol), gross exposure cap, daily
loss limit, market regime. Computes risk-based share qty (services/sizing.py)
and attaches it to signal metadata.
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
from services.portfolio_service import equity, gross_exposure
from services.sizing import size_position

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
        if approved is None:
            return False, "position size below minimum"
        return True, approved

    # ------------------------------------------------------------------

    def _reject_reason(self, signal: Signal) -> Optional[str]:
        if self._state.killed:
            return "kill switch active"

        if not self._in_market_hours():
            return "outside market hours"

        positions = self._state.open_positions
        if signal.strategy in positions:
            return "position already open for strategy"

        for other in positions.values():
            if other.symbol == signal.symbol and other.direction != signal.direction:
                return f"opposite direction to open {other.strategy} position"

        portfolio = self._state.portfolio
        marks = {signal.symbol: signal.entry_price}
        total_equity = equity(portfolio, marks, positions)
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

        if self._gross_room(signal, total_equity) <= 0:
            return "gross exposure cap reached"

        # Regime: block longs in crisis mode
        if self._state.regime == "crisis" and signal.direction == "long":
            return "crisis regime — longs blocked"

        return None

    def _gross_room(self, signal: Signal, total_equity: Decimal) -> Decimal:
        gross = gross_exposure(self._state.open_positions, {signal.symbol: signal.entry_price})
        return total_equity * config.MAX_GROSS_EXPOSURE_PCT - gross

    def _regime_mult(self) -> float:
        return {
            "bullish": config.REGIME_BULLISH_POSITION_MULT,
            "neutral": config.REGIME_NEUTRAL_POSITION_MULT,
            "bearish": config.REGIME_BEARISH_POSITION_MULT,
            "crisis": config.REGIME_CRISIS_POSITION_MULT,
        }.get(self._state.regime, 1.0)

    def _attach_qty(self, signal: Signal) -> Optional[Signal]:
        """Risk-based qty via size_position(); None if the trade is too small to take."""
        total_equity = equity(self._state.portfolio, {signal.symbol: signal.entry_price},
                              self._state.open_positions)
        regime_mult = self._regime_mult()
        qty = size_position(
            direction=signal.direction,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            strength=signal.strength,
            equity=total_equity,
            risk_per_trade_pct=config.RISK_PER_TRADE_PCT,
            max_position_pct=config.MAX_POSITION_PCT,
            regime_mult=regime_mult,
            position_pct_override=signal.metadata.get("position_pct"),
            gross_room=self._gross_room(signal, total_equity),
        )
        if qty is None:
            return None
        signal.metadata["qty"] = float(qty) if signal.direction == "long" else int(qty)
        signal.metadata["regime"] = self._state.regime
        signal.metadata["regime_mult"] = regime_mult
        return signal

    @staticmethod
    def _in_market_hours() -> bool:
        now_et = datetime.now(ET).time()
        return MARKET_OPEN <= now_et < MARKET_CLOSE
