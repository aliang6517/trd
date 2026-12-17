"""Fix 5: prev_close must be the prior regular-session (<=16:00 ET) close, not a pre-market bar."""
from datetime import datetime
from decimal import Decimal

from algo.gap_fill_strategy import ET, GapFillStrategy
from core.models import Bar


def _bar(y, m, d, hh, mm, close: str, open_: str | None = None) -> Bar:
    ts = ET.localize(datetime(y, m, d, hh, mm))
    c = Decimal(close)
    o = Decimal(open_) if open_ is not None else c
    return Bar(symbol="SPY", open=o, high=max(o, c), low=min(o, c), close=c,
               volume=1000, timestamp=ts)


def test_prev_close_ignores_premarket_and_afterhours_bars():
    s = GapFillStrategy()
    # Day 1 regular session: last regular close 500.00 at 15:59
    s.on_bars({"SPY": _bar(2024, 3, 4, 9, 30, "498.00")}, None)
    s.on_bars({"SPY": _bar(2024, 3, 4, 15, 59, "500.00")}, None)
    # Day 1 after-hours bar — must not count
    s.on_bars({"SPY": _bar(2024, 3, 4, 17, 0, "503.00")}, None)
    # Day 2 pre-market bars — must not count either
    s.on_bars({"SPY": _bar(2024, 3, 5, 8, 0, "505.00")}, None)
    s.on_bars({"SPY": _bar(2024, 3, 5, 9, 29, "505.50")}, None)
    assert s._prev_close == Decimal("500.00")

    # 9:30 bar: gap-up open 505 vs prev_close 500 (1%), closes lower -> short signal targeting 500
    sig = s.on_bars({"SPY": _bar(2024, 3, 5, 9, 30, "504.50", open_="505.00")}, None)
    assert sig is not None
    assert sig.direction == "short"
    assert sig.take_profit == Decimal("500.0")
    assert sig.metadata["prev_close"] == 500.0
