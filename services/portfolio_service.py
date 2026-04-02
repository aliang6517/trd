"""
PortfolioService — tracks cash, open position, and P&L.
Persists fills and portfolio snapshots to SQLite.
"""
import logging
from datetime import datetime, timezone
from decimal import Decimal

from alpaca.trading.client import TradingClient

from config import config
from core.models import OpenPosition, Order, Portfolio, Signal
from core.state import SharedState
from db.repository import Repository

logger = logging.getLogger(__name__)


class PortfolioService:
    def __init__(self, state: SharedState, repo: Repository) -> None:
        self._state = state
        self._repo = repo
        self._trading_client = TradingClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_API_SECRET,
            paper=config.PAPER_TRADING,
        )

    def start(self) -> None:
        """Sync cash from broker on startup."""
        try:
            account = self._trading_client.get_account()
            self._state.portfolio.cash = Decimal(str(account.cash))
            logger.info("Portfolio synced: cash=$%.2f", self._state.portfolio.cash)
        except Exception:
            logger.exception("Failed to sync portfolio from broker")

    # ------------------------------------------------------------------
    # Position lifecycle
    # ------------------------------------------------------------------

    def on_fill(self, order: Order, signal: Signal) -> OpenPosition:
        """
        Record an entry fill. Deducts cash (for longs) or notes short proceeds.
        Creates OpenPosition in shared state and persists the trade.
        """
        portfolio = self._state.portfolio
        fill_price = order.fill_price or Decimal(0)
        qty = order.quantity

        if signal.direction == "long":
            portfolio.cash -= fill_price * qty

        portfolio.timestamp = datetime.now(timezone.utc)

        pos = OpenPosition(
            symbol=order.symbol,
            direction=signal.direction,
            qty=qty,
            entry_price=fill_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            opened_at=order.filled_at or datetime.now(timezone.utc),
            strategy=signal.strategy,
            trade_id=order.id,
        )

        self._state.open_position = pos
        self._repo.save_trade(
            order, fill_price,
            trade_id=pos.trade_id,
            strategy=signal.strategy,
            round_trip_id=pos.trade_id,
            metadata=signal.metadata,
        )

        logger.info(
            "Opened: %s %s x%d @ %.4f | stop=%.4f target=%.4f | strategy=%s",
            signal.direction.upper(), order.symbol, qty, fill_price,
            signal.stop_loss, signal.take_profit, signal.strategy,
        )
        return pos

    def on_exit(self, order: Order, pos: OpenPosition, reason: str) -> None:
        """
        Record an exit fill. Computes P&L, updates cash, clears state.open_position.
        """
        portfolio = self._state.portfolio
        exit_price = order.fill_price or Decimal(0)

        if pos.direction == "long":
            pnl = (exit_price - pos.entry_price) * pos.qty
            portfolio.cash += exit_price * pos.qty
        else:  # short
            pnl = (pos.entry_price - exit_price) * pos.qty

        portfolio.realized_pnl += pnl
        portfolio.daily_pnl += pnl
        portfolio.timestamp = datetime.now(timezone.utc)

        self._state.open_position = None

        exit_trade_id = pos.trade_id + "_exit"
        self._repo.save_trade(
            order, exit_price,
            trade_id=exit_trade_id,
            strategy=pos.strategy,
            round_trip_id=pos.trade_id,
            metadata={"exit_reason": reason},
        )
        self._repo.save_portfolio_snapshot(portfolio)

        logger.info(
            "Closed: %s %s x%d @ %.4f | pnl=%.2f reason=%s | realized_pnl=%.2f",
            pos.direction.upper(), pos.symbol, pos.qty, exit_price,
            float(pnl), reason, float(portfolio.realized_pnl),
        )

    # ------------------------------------------------------------------
    # Mark-to-market + snapshot
    # ------------------------------------------------------------------

    def sync(self) -> None:
        """Persist a portfolio snapshot each tick."""
        portfolio = self._state.portfolio
        portfolio.timestamp = datetime.now(timezone.utc)
        self._repo.save_portfolio_snapshot(portfolio)
        pos = self._state.open_position
        logger.debug(
            "Portfolio: cash=%.2f open=%s realized_pnl=%.2f daily_pnl=%.2f",
            portfolio.cash,
            f"{pos.direction}/{pos.symbol}" if pos else "none",
            float(portfolio.realized_pnl),
            float(portfolio.daily_pnl),
        )
