"""Fix 6 (idempotent bar ingestion) and Fix 7 (short trailing stop seeding)."""
from datetime import datetime, timezone
from decimal import Decimal

from algo.vwap_trend_strategy import VWAPTrendStrategy
from core.models import Bar, OpenPosition


def _bar(minute: int, close: float, volume: int = 1000) -> Bar:
    # 15:00 UTC = 10:00 EST (January) — regular session
    ts = datetime(2024, 1, 16, 15, minute, tzinfo=timezone.utc)
    c = Decimal(str(close))
    return Bar(symbol="SPY", open=c, high=c + Decimal("0.10"), low=c - Decimal("0.10"),
               close=c, volume=volume, timestamp=ts)


def _short_pos(stop: str) -> OpenPosition:
    return OpenPosition(
        symbol="SPY", direction="short", qty=Decimal("10"),
        entry_price=Decimal("100"), stop_loss=Decimal(stop), take_profit=Decimal("95"),
        opened_at=datetime(2024, 1, 16, 15, 0, tzinfo=timezone.utc),
        strategy="vwap_trend", trade_id="t1",
    )


def test_same_bar_through_on_bars_and_check_exit_is_counted_once():
    s = VWAPTrendStrategy()
    bar = _bar(0, 100.0)
    s.on_bars({"SPY": bar}, None)
    snapshot = (s._bar_count, s._cum_volume, s._cum_tp_vol,
                len(s._recent_closes), len(s._vwap_history))

    # Live loop: check_exit and then on_bars on the same bar
    s.check_exit({"SPY": bar}, _short_pos("200"))
    s.on_bars({"SPY": bar}, None)

    assert (s._bar_count, s._cum_volume, s._cum_tp_vol,
            len(s._recent_closes), len(s._vwap_history)) == snapshot
    assert s._bar_count == 1


def test_new_bar_is_still_ingested():
    s = VWAPTrendStrategy()
    s.on_bars({"SPY": _bar(0, 100.0)}, None)
    s.on_bars({"SPY": _bar(1, 101.0)}, None)
    assert s._bar_count == 2
    assert len(s._recent_closes) == 2


def test_short_trailing_stop_unseeded_does_not_instantly_stop_out():
    s = VWAPTrendStrategy()
    # Build enough bars so std_dev > 0 (rolling window)
    for i in range(25):
        s.on_bars({"SPY": _bar(i, 100.0 + (0.05 if i % 2 else -0.05))}, None)
    assert s._current_std_dev > 0
    s._trailing_stop = 0.0   # unseeded, as after __init__ / session reset

    reason = s.check_exit({"SPY": _bar(30, 100.0)}, _short_pos("101.00"))

    assert reason != "trailing_stop"
    assert 0.0 < s._trailing_stop <= 101.0
