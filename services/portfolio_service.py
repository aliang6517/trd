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


def _iter_positions(positions) -> list[OpenPosition]:
    if positions is None:
        return []
    if isinstance(positions, OpenPosition):
        return [positions]
    if isinstance(positions, dict):
        return list(positions.values())
    return list(positions)


def _mark(pos: OpenPosition, last_price) -> Decimal:
    """Mark price for a position; a dict maps symbol -> price (missing = entry price)."""
    if isinstance(last_price, dict):
        return last_price.get(pos.symbol, pos.entry_price)
    return last_price


def equity(portfolio: Portfolio, last_price, positions) -> Decimal:
    """
    Compute mark-to-market equity over all open positions.

    `positions` may be a dict (state.open_positions), an iterable, a single
    OpenPosition or None. `last_price` is a Decimal applied to every position,
    or a {symbol: price} dict (symbols missing from it are marked at entry).

    - Flat:  cash
    - Long:  cash + last_price * qty   (stock held, cash was debited on fill)
    - Short: cash - last_price * qty   (stock owed, cash was credited on fill)
    """
    if last_price is None:
        return portfolio.cash
    total = portfolio.cash
    for pos in _iter_positions(positions):
        px = _mark(pos, last_price)
        total += px * pos.qty if pos.direction == "long" else -px * pos.qty
    return total


def gross_exposure(positions, last_price) -> Decimal:
    """Sum of |qty| * mark over all positions (same price conventions as equity())."""
    total = Decimal(0)
    for pos in _iter_positions(positions):
        px = _mark(pos, last_price) if last_price is not None else pos.entry_price
        total += px * pos.qty
    return total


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

    def restore_positions(self) -> bool:
        """
        Rebuild state.open_positions from the DB (entry legs with no exit leg)
        and reconcile with the broker's positions. Needed because the process
        exits at 16:00 and overnight positions (Oversold Bounce) survive only at
        the broker. Returns True if consistent.

        On any mismatch (or if the broker can't be queried) this logs an ERROR,
        sets the kill switch and leaves state.open_positions EMPTY: we never
        guess at what is held. In DRY_RUN no orders reach the broker, so the
        reconciliation is skipped.
        """
        rebuilt: dict[str, OpenPosition] = {}
        for leg in self._repo.get_open_entry_legs():
            strategy = leg.get("strategy")
            if not strategy:
                logger.error("Open entry leg %s has no strategy; cannot restore", leg["id"])
                continue
            direction = "long" if leg["side"] == "BUY" else "short"
            meta = leg["metadata"]
            # Legacy rows lack stop/target: use inert levels (never trigger) and warn
            default_stop = Decimal(0) if direction == "long" else Decimal("1e9")
            stop = Decimal(str(meta["stop_loss"])) if "stop_loss" in meta else default_stop
            target = Decimal(str(meta["take_profit"])) if "take_profit" in meta else Decimal(0)
            if "stop_loss" not in meta:
                logger.warning("Restored %s position has no stored stop; using inert stop", strategy)
            if strategy in rebuilt:
                logger.error("Multiple open legs for strategy %s in DB", strategy)
            rebuilt[strategy] = OpenPosition(
                symbol=leg["symbol"], direction=direction,
                qty=Decimal(str(leg["quantity"])), entry_price=Decimal(str(leg["fill_price"])),
                stop_loss=stop, take_profit=target,
                opened_at=datetime.fromisoformat(leg["filled_at"]),
                strategy=strategy, trade_id=leg["round_trip_id"],
            )

        if config.DRY_RUN:
            logger.info("DRY_RUN: skipping broker reconciliation; restored %d position(s)", len(rebuilt))
            self._state.open_positions = rebuilt
            return True

        try:
            broker_positions = self._trading_client.get_all_positions()
        except Exception:
            logger.exception("ERROR: could not fetch broker positions to reconcile; killing")
            self._kill_on_mismatch("broker_query_failed")
            return False

        broker: dict[str, Decimal] = {}
        for bp in broker_positions:
            qty = Decimal(str(bp.qty))
            if str(getattr(bp.side, "value", bp.side)).lower() == "short" and qty > 0:
                qty = -qty
            broker[bp.symbol] = qty
        db: dict[str, Decimal] = {}
        for p in rebuilt.values():
            db[p.symbol] = db.get(p.symbol, Decimal(0)) + (p.qty if p.direction == "long" else -p.qty)

        tol = Decimal("0.001")
        mismatches = {
            sym: (db.get(sym, Decimal(0)), broker.get(sym, Decimal(0)))
            for sym in set(db) | set(broker)
            if abs(db.get(sym, Decimal(0)) - broker.get(sym, Decimal(0))) > tol
        }
        if mismatches:
            for sym, (d, b) in mismatches.items():
                logger.error("Position mismatch %s: DB net qty=%s broker qty=%s", sym, d, b)
            self._kill_on_mismatch("position_mismatch")
            return False

        self._state.open_positions = rebuilt
        for p in rebuilt.values():
            logger.info("Restored position: %s %s x%s @ %s (%s)",
                        p.direction.upper(), p.symbol, p.qty, p.entry_price, p.strategy)
        return True

    def _kill_on_mismatch(self, reason: str) -> None:
        self._state.open_positions = {}
        self._state.kill()
        if self._bus is not None:
            self._bus.publish(Topics.KILL_SWITCH, {"reason": reason})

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

        self._state.open_positions[pos.strategy] = pos
        # stop/target are persisted so open positions can be rebuilt after a restart
        entry_meta = {
            **signal.metadata,
            "stop_loss": str(signal.stop_loss),
            "take_profit": str(signal.take_profit),
        }
        self._repo.save_trade(
            order, fill_price,
            trade_id=pos.trade_id,
            strategy=signal.strategy,
            round_trip_id=pos.trade_id,
            metadata=entry_meta,
        )

        logger.info(
            "Opened: %s %s x%d @ %.4f | stop=%.4f target=%.4f | strategy=%s",
            signal.direction.upper(), order.symbol, qty, fill_price,
            signal.stop_loss, signal.take_profit, signal.strategy,
        )
        return pos

    def on_exit(self, order: Order, pos: OpenPosition, reason: str) -> None:
        """
        Record an exit fill. Computes P&L, updates cash, removes the strategy's entry from state.open_positions.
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

        self._state.open_positions.pop(pos.strategy, None)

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
        positions = self._state.open_positions

        # Unrealized P&L summed over all open positions on the latest bar's symbol
        unrealized = Decimal(0)
        if latest_bar is not None:
            last_price = latest_bar.close
            for pos in positions.values():
                if pos.symbol != latest_bar.symbol:
                    continue
                if pos.direction == "long":
                    unrealized += (last_price - pos.entry_price) * pos.qty
                else:
                    unrealized += (pos.entry_price - last_price) * pos.qty

        # Evaluate kill switch using mark-to-market equity as the denominator
        marks = {latest_bar.symbol: latest_bar.close} if latest_bar is not None else None
        total_equity = equity(portfolio, marks, positions)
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
            ",".join(f"{p.strategy}:{p.direction}/{p.symbol}" for p in positions.values()) or "none",
            float(portfolio.realized_pnl),
            float(portfolio.daily_pnl),
            float(unrealized),
            float(total_equity),
        )
