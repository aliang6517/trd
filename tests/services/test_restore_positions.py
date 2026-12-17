"""Startup rebuild of open positions from the DB + broker reconciliation."""
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from config import config
from core.models import Order, Portfolio, Signal
from core.state import SharedState
from db.repository import Repository
from services.portfolio_service import PortfolioService


def _order(oid, side, qty, price="400"):
    now = datetime.now(timezone.utc)
    return Order(id=oid, symbol="SPY", side=side, order_type="MARKET",
                 quantity=Decimal(str(qty)), limit_price=None, status="FILLED",
                 submitted_at=now, filled_at=now, fill_price=Decimal(price))


def _signal(strategy="oversold_bounce"):
    return Signal(symbol="SPY", direction="long", strength=1.0, strategy=strategy,
                  entry_price=Decimal("400"), stop_loss=Decimal("380"),
                  take_profit=Decimal("420"), timestamp=datetime.now(timezone.utc))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DRY_RUN", False)
    repo = Repository(tmp_path / "t.db")
    state = SharedState()
    state.portfolio = Portfolio(cash=Decimal("100000"))
    with patch("services.portfolio_service.TradingClient") as tc:
        svc = PortfolioService(state, repo, MagicMock())
        yield svc, state, repo, tc.return_value
    repo.close()


def _fresh_service(repo, client):
    state = SharedState()
    state.portfolio = Portfolio(cash=Decimal("100000"))
    with patch("services.portfolio_service.TradingClient", return_value=client):
        return PortfolioService(state, repo, MagicMock()), state


def test_open_legs_query_excludes_closed_round_trips(env):
    svc, state, repo, _ = env
    a = svc.on_fill(_order("a", "BUY", 10), _signal("orb"))
    svc.on_fill(_order("b", "BUY", 5), _signal("oversold_bounce"))
    svc.on_exit(_order("a_x", "SELL", 10, "401"), a, "take_profit")
    legs = repo.get_open_entry_legs()
    assert [l["round_trip_id"] for l in legs] == ["b"]
    assert legs[0]["metadata"]["stop_loss"] == "380"


def test_rebuild_matches_broker(env):
    svc, state, repo, client = env
    svc.on_fill(_order("b", "BUY", 5), _signal())
    # simulate restart: fresh state, same DB
    client.get_all_positions.return_value = [
        SimpleNamespace(symbol="SPY", qty="5", side="long")]
    svc2, state2 = _fresh_service(repo, client)
    assert svc2.restore_positions() is True
    pos = state2.open_positions["oversold_bounce"]
    assert (pos.qty, pos.direction, pos.stop_loss) == (Decimal("5.0"), "long", Decimal("380"))
    assert state2.killed is False


def test_broker_mismatch_kills_and_restores_nothing(env):
    svc, state, repo, client = env
    svc.on_fill(_order("b", "BUY", 5), _signal())
    client.get_all_positions.return_value = [
        SimpleNamespace(symbol="SPY", qty="7", side="long")]
    svc2, state2 = _fresh_service(repo, client)
    assert svc2.restore_positions() is False
    assert state2.killed is True
    assert state2.open_positions == {}


def test_untracked_broker_position_kills(env):
    svc, state, repo, client = env
    client.get_all_positions.return_value = [
        SimpleNamespace(symbol="SPY", qty="3", side="long")]
    svc2, state2 = _fresh_service(repo, client)
    assert svc2.restore_positions() is False
    assert state2.killed is True
