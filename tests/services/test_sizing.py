from decimal import Decimal

from services.sizing import size_position

BASE = dict(entry_price=Decimal("500"), stop_loss=Decimal("495"), strength=1.0,
            equity=Decimal("100000"), risk_per_trade_pct=Decimal("0.001"),
            max_position_pct=Decimal("0.30"))


def test_risk_based_long_qty():
    # risk $100 / $5 stop distance = 20 shares ($10k notional, under the 30% cap)
    assert size_position(direction="long", **BASE) == Decimal("20.00")


def test_strength_floor_and_regime_mult():
    q = size_position(direction="long", **{**BASE, "strength": 0.1}, regime_mult=0.5)
    assert q == Decimal("5.00")   # 100 * 0.5 (floor) * 0.5 = 25 / 5


def test_notional_cap_binds():
    # tight stop -> huge raw qty; capped at 30% of equity = $30k = 60 shares
    q = size_position(direction="long", **{**BASE, "stop_loss": Decimal("499.9")})
    assert q == Decimal("60.00")


def test_override_pct_smaller_than_cap():
    q = size_position(direction="long", **{**BASE, "stop_loss": Decimal("499.9")},
                      position_pct_override=0.10)
    assert q == Decimal("20.00")


def test_gross_room_caps_qty():
    q = size_position(direction="long", **BASE, gross_room=Decimal("2500"))
    assert q == Decimal("5.00")


def test_short_whole_shares_and_sub_one_rejected():
    assert size_position(direction="short", **BASE, gross_room=Decimal("1750")) == Decimal("3")
    # 0.9 share worth of room -> rejected, not floored to 1
    assert size_position(direction="short", **BASE, gross_room=Decimal("450")) is None


def test_long_below_one_dollar_rejected():
    assert size_position(direction="long", **BASE, gross_room=Decimal("0.5")) is None


def test_zero_stop_distance_rejected():
    assert size_position(direction="long", **{**BASE, "stop_loss": Decimal("500")}) is None
