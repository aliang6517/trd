"""
Tests for PortfolioService ledger fixes:
  - Fix 1: equity() helper (flat / long / short)
  - Fix 2: short trades adjust cash on fill and exit
  - Fix 3: reset_daily() zeroes daily_pnl
  - Fix 4: sync() uses mark-to-market for kill-switch
"""
from decimal import Decimal
from unittest.mock import MagicMock, patch
import pytest

from core.event_bus import Topics
from core.models import Bar, OpenPosition, Order, Portfolio, Signal
from core.state import SharedState
from services.portfolio_service import PortfolioService, equity
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_bar(close: float, symbol: str = "SPY") -> Bar:
    p = Decimal(str(close))
    return Bar(
        symbol=symbol,
        open=p, high=p, low=p, close=p,
        volume=1_000_000,
        timestamp=datetime(2024, 1, 15, 15, 0, tzinfo=timezone.utc),
    )


def _make_order(direction: str, fill_price: float, qty: float, order_id: str = "ord1") -> Order:
    side = "BUY" if direction == "long" else "SELL"
    return Order(
        id=order_id,
        symbol="SPY",
        side=side,
        order_type="MARKET",
        quantity=Decimal(str(qty)),
        limit_price=None,
        status="FILLED",
        submitted_at=datetime(2024, 1, 15, 14, 0, tzinfo=timezone.utc),
        filled_at=datetime(2024, 1, 15, 14, 0, tzinfo=timezone.utc),
        fill_price=Decimal(str(fill_price)),
    )


def _make_signal(direction: str) -> Signal:
    return Signal(
        symbol="SPY",
        direction=direction,
        strength=0.8,
        strategy="orb",
        entry_price=Decimal("450.00"),
        stop_loss=Decimal("445.00"),
        take_profit=Decimal("460.00"),
        timestamp=datetime(2024, 1, 15, 14, 0, tzinfo=timezone.utc),
        metadata={},
    )


def _make_svc(starting_cash: float = 10_000.0) -> tuple[PortfolioService, SharedState]:
    state = SharedState()
    state.portfolio = Portfolio(cash=Decimal(str(starting_cash)))
    repo = MagicMock()
    with patch("services.portfolio_service.TradingClient"):
        svc = PortfolioService(state, repo)
    return svc, state


# ---------------------------------------------------------------------------
# Fix 1: equity() helper
# ---------------------------------------------------------------------------

class TestEquityHelper:
    def test_flat_returns_cash(self):
        p = Portfolio(cash=Decimal("10000"))
        assert equity(p, None, None) == Decimal("10000")

    def test_long_adds_market_value(self):
        p = Portfolio(cash=Decimal("5000"))
        pos = OpenPosition(
            symbol="SPY", direction="long", qty=Decimal("10"),
            entry_price=Decimal("450"), stop_loss=Decimal("440"),
            take_profit=Decimal("460"), opened_at=datetime.now(timezone.utc),
            strategy="orb", trade_id="t1",
        )
        # cash was debited at fill; last_price × qty is the unrealised market value
        result = equity(p, Decimal("455"), pos)
        assert result == Decimal("5000") + Decimal("455") * Decimal("10")

    def test_short_subtracts_market_value(self):
        p = Portfolio(cash=Decimal("15000"))
        pos = OpenPosition(
            symbol="SPY", direction="short", qty=Decimal("10"),
            entry_price=Decimal("450"), stop_loss=Decimal("460"),
            take_profit=Decimal("440"), opened_at=datetime.now(timezone.utc),
            strategy="orb", trade_id="t2",
        )
        # cash was credited at fill; we owe last_price × qty to cover
        result = equity(p, Decimal("445"), pos)
        assert result == Decimal("15000") - Decimal("445") * Decimal("10")

    def test_no_last_price_returns_cash(self):
        p = Portfolio(cash=Decimal("10000"))
        pos = OpenPosition(
            symbol="SPY", direction="long", qty=Decimal("5"),
            entry_price=Decimal("450"), stop_loss=Decimal("440"),
            take_profit=Decimal("460"), opened_at=datetime.now(timezone.utc),
            strategy="orb", trade_id="t3",
        )
        result = equity(p, None, pos)
        assert result == Decimal("10000")


# ---------------------------------------------------------------------------
# Fix 2: short trades adjust cash
# ---------------------------------------------------------------------------

class TestShortCashAdjustment:
    def test_short_fill_credits_cash(self):
        """Entering a short should CREDIT cash by fill_price × qty."""
        svc, state = _make_svc(10_000.0)
        order = _make_order("short", fill_price=450.0, qty=10)
        signal = _make_signal("short")

        svc.on_fill(order, signal)

        # 10_000 + 450 * 10 = 14_500
        assert state.portfolio.cash == Decimal("14500.00")
        assert "orb" in state.open_positions
        assert state.open_positions["orb"].direction == "short"

    def test_short_exit_debits_cash(self):
        """Covering a short should DEBIT cash by cover_price × qty."""
        svc, state = _make_svc(14_500.0)   # as if already credited on fill

        pos = OpenPosition(
            symbol="SPY", direction="short", qty=Decimal("10"),
            entry_price=Decimal("450"), stop_loss=Decimal("460"),
            take_profit=Decimal("440"), opened_at=datetime.now(timezone.utc),
            strategy="orb", trade_id="ord1",
        )
        state.open_positions[pos.strategy] = pos

        # Cover at 440 — profitable short
        exit_order = Order(
            id="ord1_exit", symbol="SPY", side="BUY", order_type="MARKET",
            quantity=Decimal("10"), limit_price=None, status="FILLED",
            submitted_at=datetime.now(timezone.utc),
            filled_at=datetime.now(timezone.utc),
            fill_price=Decimal("440"),
        )
        svc.on_exit(exit_order, pos, reason="take_profit")

        # cash: 14_500 - 440 * 10 = 10_100
        assert state.portfolio.cash == Decimal("10100.00")
        # pnl: (450 - 440) * 10 = 100
        assert state.portfolio.realized_pnl == Decimal("100")
        assert state.open_positions == {}

    def test_long_round_trip_cash_consistency(self):
        """Long round-trip: cash after exit = starting_cash + pnl."""
        svc, state = _make_svc(10_000.0)

        fill_order = _make_order("long", fill_price=450.0, qty=10)
        signal = _make_signal("long")
        pos = svc.on_fill(fill_order, signal)

        # cash: 10_000 - 450*10 = 5_500
        assert state.portfolio.cash == Decimal("5500.00")

        exit_order = Order(
            id="ord1_exit", symbol="SPY", side="SELL", order_type="MARKET",
            quantity=Decimal("10"), limit_price=None, status="FILLED",
            submitted_at=datetime.now(timezone.utc),
            filled_at=datetime.now(timezone.utc),
            fill_price=Decimal("455"),
        )
        svc.on_exit(exit_order, pos, reason="take_profit")

        # cash: 5_500 + 455*10 = 10_050;  pnl = (455-450)*10 = 50
        assert state.portfolio.cash == Decimal("10050.00")
        assert state.portfolio.realized_pnl == Decimal("50")

    def test_short_round_trip_cash_consistency(self):
        """Short round-trip: cash after cover = starting_cash + pnl."""
        svc, state = _make_svc(10_000.0)

        fill_order = _make_order("short", fill_price=450.0, qty=10)
        signal = _make_signal("short")
        pos = svc.on_fill(fill_order, signal)

        # cash: 10_000 + 450*10 = 14_500
        assert state.portfolio.cash == Decimal("14500.00")

        exit_order = Order(
            id="ord1_exit", symbol="SPY", side="BUY", order_type="MARKET",
            quantity=Decimal("10"), limit_price=None, status="FILLED",
            submitted_at=datetime.now(timezone.utc),
            filled_at=datetime.now(timezone.utc),
            fill_price=Decimal("445"),
        )
        svc.on_exit(exit_order, pos, reason="take_profit")

        # cash: 14_500 - 445*10 = 10_050;  pnl = (450-445)*10 = 50
        assert state.portfolio.cash == Decimal("10050.00")
        assert state.portfolio.realized_pnl == Decimal("50")


# ---------------------------------------------------------------------------
# Fix 3: reset_daily zeroes daily_pnl
# ---------------------------------------------------------------------------

class TestResetDaily:
    def test_reset_daily_zeroes_pnl(self):
        svc, state = _make_svc()
        state.portfolio.daily_pnl = Decimal("-250.00")

        svc.reset_daily()

        assert state.portfolio.daily_pnl == Decimal("0")

    def test_reset_daily_does_not_touch_realized_pnl(self):
        svc, state = _make_svc()
        state.portfolio.realized_pnl = Decimal("500.00")
        state.portfolio.daily_pnl = Decimal("-100.00")

        svc.reset_daily()

        assert state.portfolio.realized_pnl == Decimal("500.00")
        assert state.portfolio.daily_pnl == Decimal("0")


# ---------------------------------------------------------------------------
# Fix 4: mark-to-market kill switch in sync()
# ---------------------------------------------------------------------------

class TestMarkToMarketKillSwitch:
    def test_sync_triggers_kill_on_unrealized_drawdown(self):
        """
        Position is open with an unrealized loss large enough to breach 2%.
        sync() should set state.killed = True even though no exit has occurred.
        """
        svc, state = _make_svc(10_000.0)

        # Open a long at 450 with 20 shares
        # cash after fill = 10_000 - 450*20 = 1_000
        pos = OpenPosition(
            symbol="SPY", direction="long", qty=Decimal("20"),
            entry_price=Decimal("450"), stop_loss=Decimal("440"),
            take_profit=Decimal("460"), opened_at=datetime.now(timezone.utc),
            strategy="orb", trade_id="t1",
        )
        state.portfolio.cash = Decimal("1000")   # cash after fill
        state.open_positions[pos.strategy] = pos
        state.portfolio.daily_pnl = Decimal("0")

        # Last price = 440 → unrealized = (440-450)*20 = -200
        # equity = 1000 + 440*20 = 9800; loss = 200/9800 ≈ 2.04% ≥ 2% threshold
        bar = _make_bar(440.0)
        svc.sync(latest_bar=bar)

        assert state.killed is True

    def test_sync_kill_publishes_kill_switch_and_snapshots_equity(self):
        state = SharedState()
        state.portfolio = Portfolio(cash=Decimal("1000"))
        bus = MagicMock()
        repo = MagicMock()
        with patch("services.portfolio_service.TradingClient"):
            svc = PortfolioService(state, repo, bus)
        state.open_positions["orb"] = OpenPosition(
            symbol="SPY", direction="long", qty=Decimal("20"),
            entry_price=Decimal("450"), stop_loss=Decimal("440"),
            take_profit=Decimal("460"), opened_at=datetime.now(timezone.utc),
            strategy="orb", trade_id="t1",
        )

        svc.sync(latest_bar=_make_bar(440.0))

        bus.publish.assert_called_once_with(Topics.KILL_SWITCH, {"reason": "daily_loss_limit"})
        _, kwargs = repo.save_portfolio_snapshot.call_args
        assert kwargs["total_value"] == Decimal("1000") + Decimal("440") * Decimal("20")

    def test_sync_does_not_trigger_kill_on_small_drawdown(self):
        svc, state = _make_svc(10_000.0)

        pos = OpenPosition(
            symbol="SPY", direction="long", qty=Decimal("20"),
            entry_price=Decimal("450"), stop_loss=Decimal("440"),
            take_profit=Decimal("460"), opened_at=datetime.now(timezone.utc),
            strategy="orb", trade_id="t2",
        )
        state.portfolio.cash = Decimal("1000")
        state.open_positions[pos.strategy] = pos
        state.portfolio.daily_pnl = Decimal("0")

        # Last price = 449 → unrealized = (449-450)*20 = -20
        # equity = 1000 + 449*20 = 9980; loss = 20/9980 ≈ 0.2% < 2%
        bar = _make_bar(449.0)
        svc.sync(latest_bar=bar)

        assert state.killed is False

    def test_sync_flat_no_kill_without_realized_loss(self):
        svc, state = _make_svc(10_000.0)
        state.portfolio.daily_pnl = Decimal("0")

        bar = _make_bar(450.0)
        svc.sync(latest_bar=bar)

        assert state.killed is False


# ---------------------------------------------------------------------------
# Multiple concurrent positions
# ---------------------------------------------------------------------------

def _pos(strategy, direction, qty, entry, trade_id=None):
    return OpenPosition(
        symbol="SPY", direction=direction, qty=Decimal(str(qty)),
        entry_price=Decimal(str(entry)), stop_loss=Decimal("1"),
        take_profit=Decimal("1000"), opened_at=datetime.now(timezone.utc),
        strategy=strategy, trade_id=trade_id or strategy,
    )


class TestMultiplePositions:
    def test_equity_sums_over_positions(self):
        p = Portfolio(cash=Decimal("1000"))
        positions = {"a": _pos("a", "long", 10, 450), "b": _pos("b", "long", 5, 450)}
        assert equity(p, Decimal("440"), positions) == Decimal("1000") + Decimal("440") * 15

    def test_kill_switch_marks_both_positions(self):
        """Each position alone is a ~1% loss; together they breach 2%."""
        svc, state = _make_svc()
        state.portfolio.cash = Decimal("1000")
        state.open_positions["a"] = _pos("a", "long", 10, 450)
        state.open_positions["b"] = _pos("b", "long", 10, 450)
        # price 440: unrealized = -100 each = -200; equity = 1000 + 8800 = 9800 -> 2.04%
        svc.sync(latest_bar=_make_bar(440.0))
        assert state.killed is True

    def test_one_position_alone_does_not_kill(self):
        svc, state = _make_svc()
        state.portfolio.cash = Decimal("5500")
        state.open_positions["a"] = _pos("a", "long", 10, 450)
        svc.sync(latest_bar=_make_bar(440.0))   # -100 / 9900 ~ 1%
        assert state.killed is False

    def test_exit_removes_only_that_strategy(self):
        svc, state = _make_svc()
        a, b = _pos("a", "long", 10, 450), _pos("b", "short", 5, 450)
        state.open_positions.update({"a": a, "b": b})
        order = _make_order("long", 455.0, 10, "a_exit")
        order.side = "SELL"
        svc.on_exit(order, a, "take_profit")
        assert list(state.open_positions) == ["b"]
