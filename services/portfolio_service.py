"""
PortfolioService — tracks cash, open position, and P&L.
Persists fills and portfolio snapshots to SQLite.
"""
import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from alpaca.trading.client import TradingClient

from config import config
from core.event_bus import EventBus, Topics
from core.models import Bar, OpenPosition, Order, Portfolio, Signal
from core.state import SharedState
from db.repository import Repository

logger = logging.getLogger(__name__)


def equity(portfolio: Portfolio, last_price: Optional[Decimal], pos: Optional[OpenPosition]) -> Decimal:
    """
    Compute mark-to-market equity.

    - Flat:  cash
    - Long:  cash + last_price * qty   (stock held, cash was debited on fill)
    - Short: cash - last_price * qty   (stock owed, cash was credited on fill)
    """
    if pos is None or last_price is None:
        return portfolio.cash
    if pos.direction == "long":
        return portfolio.cash + last_price * pos.qty
    else:  # short
        return portfolio.cash - last_price * pos.qty


class PortfolioService:
    def __init__(self, state: SharedState, repo: Repository, bus: Optional[EventBus] = None) -> None:
        self._state = state
        self._repo = repo
        self._bus = bus   # used for kill-switch broadcast from sync()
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
        else:  # short — receive proceeds
            portfolio.cash += fill_price * qty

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
        else:  # short — pay cover cost
            pnl = (pos.entry_price - exit_price) * pos.qty
            portfolio.cash -= exit_price * pos.qty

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

    def reset_daily(self) -> None:
        """Zero out daily_pnl at the start of each session (9:30 AM ET cron job)."""
        self._state.portfolio.daily_pnl = Decimal(0)
        logger.info("Daily P&L reset for new session.")

    def sync(self, latest_bar: Optional[Bar] = None) -> None:
        """
        Persist a portfolio snapshot each tick.

        Also evaluates the intraday kill-switch using mark-to-market equity:
          realized_daily_pnl + unrealized_pnl  vs  starting equity

        Pass the most recent Bar so we can compute unrealized P&L on open positions.
        """
        portfolio = self._state.portfolio
        pos = self._state.open_position

        # Compute unrealized P&L from the live price
        unrealized = Decimal(0)
        if pos is not None and latest_bar is not None:
            last_price = latest_bar.close
            if pos.direction == "long":
                unrealized = (last_price - pos.entry_price) * pos.qty
            else:
                unrealized = (pos.entry_price - last_price) * pos.qty

        # Evaluate kill switch using mark-to-market equity as the denominator
        last_price = latest_bar.close if latest_bar is not None else None
        total_equity = equity(portfolio, last_price, pos)
        if total_equity > 0 and not self._state.killed:
            intraday_pnl = portfolio.daily_pnl + unrealized
            daily_loss_pct = -intraday_pnl / total_equity
            if daily_loss_pct >= config.MAX_DAILY_LOSS_PCT:
                logger.error(
                    "Kill switch triggered in sync(): intraday loss %.2f%% (realized=%.2f unrealized=%.2f)",
                    float(daily_loss_pct * 100),
                    float(portfolio.daily_pnl),
                    float(unrealized),
                )
                self._state.kill()
                if self._bus is not None:
                    self._bus.publish(Topics.KILL_SWITCH, {"reason": "daily_loss_limit"})

        portfolio.timestamp = datetime.now(timezone.utc)
        self._repo.save_portfolio_snapshot(portfolio, total_value=total_equity)

        logger.debug(
            "Portfolio: cash=%.2f open=%s realized_pnl=%.2f daily_pnl=%.2f unrealized=%.2f equity=%.2f",
            portfolio.cash,
            f"{pos.direction}/{pos.symbol}" if pos else "none",
            float(portfolio.realized_pnl),
            float(portfolio.daily_pnl),
            float(unrealized),
            float(total_equity),
        )
