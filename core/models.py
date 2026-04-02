from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Literal, Optional


@dataclass
class Bar:
    symbol: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    timestamp: datetime
    vwap: Decimal | None = None


@dataclass
class Signal:
    """Entry signal produced by an algo strategy."""
    symbol: str
    direction: Literal["long", "short"]
    strength: float          # 0.0 – 1.0
    strategy: str            # "orb" | "gap_fill" | "momentum"
    entry_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    timestamp: datetime
    metadata: dict = field(default_factory=dict)


@dataclass
class OpenPosition:
    """A live directional position (single leg)."""
    symbol: str
    direction: Literal["long", "short"]
    qty: Decimal
    entry_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    opened_at: datetime
    strategy: str
    trade_id: str            # links entry + exit orders in DB

    @property
    def unrealized_pnl(self) -> Decimal:
        """Placeholder — real calc done by PortfolioService with live prices."""
        return Decimal(0)


@dataclass
class Order:
    id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    order_type: Literal["MARKET", "LIMIT"]
    quantity: Decimal
    limit_price: Decimal | None
    status: Literal["PENDING", "SUBMITTED", "FILLED", "CANCELLED", "FAILED"]
    submitted_at: datetime
    filled_at: datetime | None = None
    fill_price: Decimal | None = None
    broker_id: str | None = None


@dataclass
class Portfolio:
    cash: Decimal
    realized_pnl: Decimal = Decimal(0)
    daily_pnl: Decimal = Decimal(0)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def total_value(self) -> Decimal:
        return self.cash
