"""RiskService: concurrent positions, opposite-direction block, gross cap, sizing."""
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from core.models import OpenPosition, Portfolio, Signal
from core.state import SharedState
from config import config
from services.risk_service import RiskService


def _pos(strategy, direction="long", qty="10", price="500", symbol="SPY"):
    return OpenPosition(symbol=symbol, direction=direction, qty=Decimal(qty),
                        entry_price=Decimal(price), stop_loss=Decimal("490"),
                        take_profit=Decimal("510"), opened_at=datetime.now(timezone.utc),
                        strategy=strategy, trade_id=strategy)


def _sig(strategy, direction="long", entry="500", stop="495", **meta):
    return Signal(symbol="SPY", direction=direction, strength=1.0, strategy=strategy,
                  entry_price=Decimal(entry), stop_loss=Decimal(stop),
                  take_profit=Decimal("510"), timestamp=datetime.now(timezone.utc),
                  metadata=dict(meta))


@pytest.fixture
def risk():
    state = SharedState()
    state.portfolio = Portfolio(cash=Decimal("100000"))
    # Pin risk-per-trade so the expected quantities don't depend on the config default
    with patch.object(RiskService, "_in_market_hours", return_value=True), \
         patch.object(config, "RISK_PER_TRADE_PCT", Decimal("0.001")):
        yield RiskService(state, MagicMock()), state


def _open(state, pos):
    """Record a position the way PortfolioService.on_fill would (cash conventions)."""
    state.open_positions[pos.strategy] = pos
    notional = pos.entry_price * pos.qty
    state.portfolio.cash += -notional if pos.direction == "long" else notional


def test_two_same_direction_strategies_open_at_once(risk):
    svc, state = risk
    ok, res = svc.check_signal(_sig("orb"))
    assert ok and res.metadata["qty"] == 20.0
    _open(state, _pos("orb", qty="20"))
    ok, res = svc.check_signal(_sig("gap_fill"))
    assert ok and res.metadata["qty"] > 0


def test_same_strategy_rejected_while_open(risk):
    svc, state = risk
    _open(state, _pos("orb"))
    ok, reason = svc.check_signal(_sig("orb"))
    assert not ok and "already open" in reason


def test_opposite_direction_rejected(risk):
    svc, state = risk
    _open(state, _pos("orb", "long"))
    ok, reason = svc.check_signal(_sig("gap_fill", "short"))
    assert not ok and reason == "opposite direction to open orb position"


def test_gross_exposure_cap(risk):
    svc, state = risk
    # $60k long already = 60% of ~$100k equity -> no room
    _open(state, _pos("orb", qty="120"))
    ok, reason = svc.check_signal(_sig("gap_fill"))
    assert not ok and "gross exposure" in reason


def test_gross_room_limits_qty(risk):
    svc, state = risk
    _open(state, _pos("orb", qty="100"))   # $50k open; room = 60k - 50k = $10k
    ok, res = svc.check_signal(_sig("gap_fill", stop="499"))  # raw qty 100, cap 30% = 60
    assert ok and res.metadata["qty"] == 20.0   # 10k / 500


def test_short_below_one_share_rejected(risk):
    svc, state = risk
    _open(state, _pos("orb", "short", qty="119.5"))   # room $250 = half a share
    ok, reason = svc.check_signal(_sig("gap_fill", "short"))
    assert not ok and reason == "position size below minimum"
