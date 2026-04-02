"""
ExecutionService — submits single-leg market orders to Alpaca.

Each strategy trades one leg at a time (long or short).
DRY_RUN mode logs the intended action without hitting the broker.
"""
import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from config import config
from core.models import Bar, OpenPosition, Order, Signal

logger = logging.getLogger(__name__)


class ExecutionService:
    def __init__(self) -> None:
        self._client = TradingClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_API_SECRET,
            paper=config.PAPER_TRADING,
        )

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------

    def execute_entry(
        self,
        signal: Signal,
        bars: dict[str, Bar],
    ) -> Optional[Order]:
        """
        Submit a market order for the signal direction.
        Returns the filled Order on success, or None on failure.
        """
        bar = bars.get(signal.symbol)
        if bar is None:
            logger.error("Missing bar for entry execution: %s", signal.symbol)
            return None

        qty = signal.metadata.get("qty", 1)
        side = "BUY" if signal.direction == "long" else "SELL"
        order = self._make_order(signal.symbol, side, qty)

        if config.DRY_RUN:
            logger.info(
                "[DRY RUN] Entry: %s %s x%d @ ~%.4f | strategy=%s strength=%.2f",
                side, signal.symbol, qty, bar.close,
                signal.strategy, signal.strength,
            )
            return self._fill(order, bar.close)

        return self._submit(order, bar)

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def execute_exit(
        self,
        pos: OpenPosition,
        bars: dict[str, Bar],
        reason: str,
    ) -> Optional[Order]:
        """
        Close the position. Long → SELL; Short → BUY to cover.
        Returns the filled Order on success, or None on failure.
        """
        bar = bars.get(pos.symbol)
        if bar is None:
            logger.error("Missing bar for exit execution: %s", pos.symbol)
            return None

        side = "SELL" if pos.direction == "long" else "BUY"
        order = self._make_order(pos.symbol, side, float(pos.qty))

        if config.DRY_RUN:
            logger.info(
                "[DRY RUN] Exit: %s %s x%d @ ~%.4f | reason=%s strategy=%s",
                side, pos.symbol, pos.qty, bar.close, reason, pos.strategy,
            )
            return self._fill(order, bar.close, reason)

        return self._submit(order, bar, reason)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_order(symbol: str, side: str, qty: float) -> Order:
        return Order(
            id=str(uuid.uuid4()),
            symbol=symbol,
            side=side,
            order_type="MARKET",
            quantity=Decimal(str(qty)),
            limit_price=None,
            status="PENDING",
            submitted_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def _fill(order: Order, price: Decimal, reason: str = "") -> Order:
        order.status = "FILLED"
        order.fill_price = price
        order.filled_at = datetime.now(timezone.utc)
        if reason:
            order.metadata = {"exit_reason": reason}  # type: ignore[attr-defined]
        return order

    def _submit(self, order: Order, bar: Bar, exit_reason: str = "") -> Optional[Order]:
        side_enum = OrderSide.BUY if order.side == "BUY" else OrderSide.SELL
        try:
            resp = self._client.submit_order(MarketOrderRequest(
                symbol=order.symbol,
                qty=float(order.quantity),
                side=side_enum,
                time_in_force=TimeInForce.DAY,
            ))
            order.broker_id = str(resp.id)
            order.status = "FILLED"
            order.fill_price = bar.close   # optimistic; real fill from broker events
            order.filled_at = datetime.now(timezone.utc)
            if exit_reason:
                order.metadata = {"exit_reason": exit_reason}  # type: ignore[attr-defined]
            logger.info("Submitted %s %s x%d broker_id=%s",
                        order.side, order.symbol, order.quantity, order.broker_id)
            return order
        except Exception:
            order.status = "FAILED"
            logger.exception("Failed to submit %s %s", order.side, order.symbol)
            return None
