"""
Fix 8: session detection uses the ET date, not the UTC date.

Boundary case: 2024-01-16 23:30 UTC == 18:30 EST on Jan 16, and
2024-01-17 00:30 UTC == 19:30 EST on Jan 16. The UTC date differs, but both
belong to the SAME ET session, so no rollover should happen.
"""
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from algo.midday_reversal_strategy import MidDayReversalStrategy
from algo.momentum_strategy import MomentumStrategy
from algo.orb_strategy import ORBStrategy
from core.models import Bar


def _bar(ts: datetime, price: str) -> Bar:
    p = Decimal(price)
    return Bar(symbol="SPY", open=p, high=p, low=p, close=p, volume=1000, timestamp=ts)


@pytest.mark.parametrize("cls", [ORBStrategy, MomentumStrategy, MidDayReversalStrategy])
def test_utc_midnight_crossing_is_same_et_session(cls):
    s = cls()
    s.on_bars({"SPY": _bar(datetime(2024, 1, 16, 23, 30, tzinfo=timezone.utc), "470")}, None)
    s.on_bars({"SPY": _bar(datetime(2024, 1, 17, 0, 30, tzinfo=timezone.utc), "471")}, None)

    assert str(s._session_date) == "2024-01-16"
    assert len(s._session_opens) == 1   # trend buffer not poisoned by a fake new session


@pytest.mark.parametrize("cls", [ORBStrategy, MomentumStrategy, MidDayReversalStrategy])
def test_next_et_morning_is_new_session(cls):
    s = cls()
    s.on_bars({"SPY": _bar(datetime(2024, 1, 16, 20, 59, tzinfo=timezone.utc), "470")}, None)  # 15:59 EST
    s.on_bars({"SPY": _bar(datetime(2024, 1, 17, 14, 30, tzinfo=timezone.utc), "472")}, None)  # 09:30 EST

    assert str(s._session_date) == "2024-01-17"
    assert len(s._session_opens) == 2
