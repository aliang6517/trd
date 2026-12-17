"""Tests for backtest/fills.py (fills, costs, metrics) and the intraday engine."""
import math
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from backtest.engine import group_sessions, run_intraday
from backtest.fills import (COSTS, CostModel, Trade, build_trade, compute_metrics,
                            next_open_fill, resolve_stop_target, sharpe_from_returns)
from core.models import Bar, Signal

ZERO = CostModel(slippage_per_share=0.0, taf_per_share=0.0, sec_fee_rate=0.0,
                 borrow_rate_annual=0.0, moc_extra_slippage=0.0)


# ---------------------------------------------------------------------------
# Fills
# ---------------------------------------------------------------------------

def test_next_bar_open_fill():
    opens = [100.0, 101.0, 102.0]
    assert next_open_fill(opens, 0) == 101.0
    assert next_open_fill(opens, 1) == 102.0
    assert next_open_fill(opens, 2) is None      # no next bar -> no fill


def test_long_stop_gap_through_fills_at_open():
    # bar opens at 98, below the 99 stop -> fill at the open, not the stop
    assert resolve_stop_target("long", 98.0, 99.5, 97.0, 99.0, 105.0) == ("stop_loss", 98.0)


def test_long_stop_touched_intrabar_fills_at_stop():
    assert resolve_stop_target("long", 100.0, 100.5, 98.5, 99.0, 105.0) == ("stop_loss", 99.0)


def test_short_stop_gap_and_intrabar():
    assert resolve_stop_target("short", 102.0, 103.0, 101.0, 101.0, 95.0) == ("stop_loss", 102.0)
    assert resolve_stop_target("short", 100.0, 101.5, 99.5, 101.0, 95.0) == ("stop_loss", 101.0)


def test_target_fills_at_target_or_open_if_gapped():
    assert resolve_stop_target("long", 100.0, 106.0, 99.5, 98.0, 105.0) == ("take_profit", 105.0)
    assert resolve_stop_target("long", 106.0, 107.0, 105.5, 98.0, 105.0) == ("take_profit", 106.0)
    assert resolve_stop_target("short", 94.0, 95.0, 93.0, 102.0, 95.0) == ("take_profit", 94.0)


def test_stop_before_target_when_both_touch():
    # wide bar touches both 98 stop and 105 target -> stop wins
    assert resolve_stop_target("long", 100.0, 106.0, 97.0, 98.0, 105.0) == ("stop_loss", 98.0)
    assert resolve_stop_target("short", 100.0, 103.0, 94.0, 102.0, 95.0) == ("stop_loss", 102.0)


def test_no_touch_returns_none():
    assert resolve_stop_target("long", 100.0, 101.0, 99.5, 98.0, 105.0) is None
    assert resolve_stop_target("long", 100.0, 101.0, 99.5, None, 0.0) is None


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------

T0 = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)


def test_long_round_trip_costs():
    t = build_trade("x", "long", "SPY", T0, T0 + timedelta(hours=1),
                    entry_ref=100.0, exit_ref=101.0, qty=1000, reason="r")
    assert t.gross_pnl == pytest.approx(1000.0)
    assert t.slippage == pytest.approx(0.01 * 1000 * 2)               # $20
    sell_px = 101.0 - 0.01
    expected_fees = 1000 * 0.000166 + 1000 * sell_px * 0.0000278      # TAF + SEC on the sell
    assert t.fees == pytest.approx(expected_fees)
    assert t.borrow == 0.0
    assert t.net_pnl == pytest.approx(1000.0 - 20.0 - expected_fees)


def test_short_round_trip_costs_include_borrow_and_sell_on_entry():
    hold = timedelta(days=10)
    t = build_trade("x", "short", "SPY", T0, T0 + hold,
                    entry_ref=100.0, exit_ref=99.0, qty=500, reason="r")
    assert t.gross_pnl == pytest.approx(500.0)
    assert t.slippage == pytest.approx(0.01 * 500 * 2)
    sell_px = 100.0 - 0.01                                            # short entry is the SELL
    expected_fees = 500 * 0.000166 + 500 * sell_px * 0.0000278
    assert t.fees == pytest.approx(expected_fees)
    expected_borrow = 500 * sell_px * 0.003 * (10 * 86400) / (365 * 86400)
    assert t.borrow == pytest.approx(expected_borrow)
    assert t.net_pnl == pytest.approx(500.0 - 10.0 - expected_fees - expected_borrow)


def test_taf_is_capped_per_trade():
    t = build_trade("x", "long", "SPY", T0, T0 + timedelta(minutes=5),
                    100.0, 100.0, qty=1_000_000, reason="r")
    sec = 1_000_000 * (100.0 - 0.01) * 0.0000278
    assert t.fees == pytest.approx(8.30 + sec)                        # TAF capped at $8.30


def test_costs_configurable_in_one_place():
    m = CostModel(slippage_per_share=0.05, commission_per_share=0.005)
    t = build_trade("x", "long", "SPY", T0, T0 + timedelta(minutes=1),
                    10.0, 10.0, qty=100, reason="r", model=m)
    assert t.slippage == pytest.approx(10.0)
    assert t.fees >= 2 * 100 * 0.005
    assert COSTS.slippage_per_share == 0.01 and COSTS.borrow_rate_annual == 0.003


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _trade(day: date, pnl: float) -> Trade:
    ts = datetime(day.year, day.month, day.day, 15, 0, tzinfo=timezone.utc)
    return Trade("x", "long", "SPY", ts, ts, 100.0, 100.0, 1.0, "r",
                 gross_pnl=pnl, slippage=0.0, fees=0.0, borrow=0.0)


def test_sharpe_includes_flat_days():
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(10)]
    trades = [_trade(dates[2], 1000.0), _trade(dates[6], -500.0)]
    m = compute_metrics(trades, dates, None, starting_cash=100_000.0)

    # expected: 10-day series with 8 zero-return days
    eq, rets, prev = 100_000.0, [], 100_000.0
    pnl = [0, 0, 1000, 0, 0, 0, -500, 0, 0, 0]
    for p in pnl:
        eq += p
        rets.append((eq - prev) / prev)
        prev = eq
    mean = sum(rets) / 10
    std = math.sqrt(sum((r - mean) ** 2 for r in rets) / 9)
    assert m.sharpe == pytest.approx(mean / std * math.sqrt(252))

    # trade-days-only series would give a different (inflated) number
    only = [1000 / 100_000, -500 / 101_000]
    m2 = sharpe_from_returns(only)
    assert m2 != pytest.approx(m.sharpe)
    assert m.n_trades == 2 and m.win_rate == 50.0
    assert m.net_pnl == pytest.approx(500.0)
    assert m.max_dd_pct == pytest.approx(500 / 101_000 * 100)


def test_flat_strategy_has_zero_sharpe_and_no_trades():
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(5)]
    m = compute_metrics([], dates, None)
    assert m.sharpe == 0.0 and m.n_trades == 0 and m.return_pct == 0.0


# ---------------------------------------------------------------------------
# Engine: signal on bar t fills at bar t+1 open
# ---------------------------------------------------------------------------

class _OneShot:
    """Signals long on its 2nd bar; exits on the 4th bar's close."""
    name = "oneshot"

    def __init__(self):
        self.n = 0

    def on_bars(self, bars, open_position):
        self.n += 1
        bar = bars["SPY"]
        if self.n == 2:
            return Signal(symbol="SPY", direction="long", strength=1.0, strategy=self.name,
                          entry_price=bar.close, stop_loss=Decimal("50"), take_profit=Decimal("500"),
                          timestamp=bar.timestamp, metadata={})
        return None

    def check_exit(self, bars, pos):
        self.n += 1
        return "done" if self.n >= 5 else None


def _bar(i, o, h, l, c):
    ts = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc) + timedelta(minutes=i)
    return Bar(symbol="SPY", open=Decimal(str(o)), high=Decimal(str(h)), low=Decimal(str(l)),
               close=Decimal(str(c)), volume=1000, timestamp=ts)


def test_engine_fills_signal_at_next_bar_open_and_exit_at_following_open():
    bars = [
        _bar(0, 100, 101, 99, 100),
        _bar(1, 100, 101, 99, 100.5),   # signal generated at this close (100.5)
        _bar(2, 103, 104, 102, 103.5),  # entry fills at this OPEN = 103
        _bar(3, 104, 105, 103, 104),
        _bar(4, 104, 105, 103, 104.5),  # exit signalled on this close
        _bar(5, 106, 107, 105, 106.5),  # exit fills at this OPEN = 106
        _bar(6, 106, 107, 105, 106),
    ]
    trades = run_intraday(group_sessions(bars), {"SPY": [_OneShot()]},
                          lambda s, px, eq: 10.0, 100_000.0, model=ZERO)
    assert len(trades) == 1
    t = trades[0]
    assert t.entry_price == 103.0 and t.exit_price == 106.0
    assert t.entry_time == bars[2].timestamp and t.exit_time == bars[5].timestamp
    assert t.gross_pnl == pytest.approx(30.0)


def test_engine_gap_through_stop_fills_at_open():
    class _Stopper(_OneShot):
        def on_bars(self, bars, open_position):
            sig = super().on_bars(bars, open_position)
            if sig is not None:
                sig.stop_loss = Decimal("102")
            return sig

    bars = [
        _bar(0, 100, 101, 99, 100),
        _bar(1, 100, 101, 99, 100.5),
        _bar(2, 103, 104, 102.5, 103.5),   # fills at 103
        _bar(3, 100, 100.5, 99, 99.5),     # gaps below the 102 stop -> exit at OPEN 100
        _bar(4, 99, 100, 98, 99),
    ]
    trades = run_intraday(group_sessions(bars), {"SPY": [_Stopper()]},
                          lambda s, px, eq: 10.0, 100_000.0, model=ZERO)
    assert trades[0].exit_reason == "stop_loss" and trades[0].exit_price == 100.0
