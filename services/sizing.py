"""
Pure position-sizing math, shared by RiskService (live) and the backtester so
both size trades with exactly the same code.
"""
from decimal import ROUND_DOWN, Decimal
from typing import Optional, Union

Num = Union[Decimal, int, float, str]

MIN_LONG_NOTIONAL = Decimal("1")   # Alpaca fractional orders need >= $1 notional
MIN_STRENGTH = 0.5


def _d(x: Num) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def size_position(
    *,
    direction: str,
    entry_price: Num,
    stop_loss: Num,
    strength: float,
    equity: Num,
    risk_per_trade_pct: Num,
    max_position_pct: Num,
    regime_mult: Num = 1,
    position_pct_override: Optional[Num] = None,
    gross_room: Optional[Num] = None,
) -> Optional[Decimal]:
    """
    Risk-based share quantity, or None if the trade should be rejected.

      risk_dollars = equity * risk_per_trade_pct * regime_mult * max(strength, 0.5)
      qty          = risk_dollars / |entry - stop|
      notional cap = equity * min(max_position_pct, position_pct_override)
      also capped by `gross_room` (remaining gross-exposure room in dollars).

    Shorts are whole shares (rounded down); longs are 2dp fractional (rounded
    down). Rejects (None) rather than flooring: shorts < 1 share, longs < $1
    notional, non-positive equity or a zero stop distance.
    """
    equity_d, entry = _d(equity), _d(entry_price)
    stop_dist = abs(entry - _d(stop_loss))
    if equity_d <= 0 or entry <= 0 or stop_dist <= 0:
        return None

    risk_dollars = (equity_d * _d(risk_per_trade_pct) * _d(regime_mult)
                    * _d(max(strength, MIN_STRENGTH)))
    qty = risk_dollars / stop_dist

    cap_pct = _d(max_position_pct)
    if position_pct_override is not None:
        cap_pct = min(cap_pct, _d(position_pct_override))
    max_notional = equity_d * cap_pct
    if gross_room is not None:
        max_notional = min(max_notional, max(_d(gross_room), Decimal(0)))
    qty = min(qty, max_notional / entry)

    if direction == "short":
        qty = qty.to_integral_value(rounding=ROUND_DOWN)
        return qty if qty >= 1 else None
    qty = qty.quantize(Decimal("0.01"), rounding=ROUND_DOWN)
    return qty if qty * entry >= MIN_LONG_NOTIONAL else None
