"""
Backtest & grid-search optimizer for the Midday Reversal (MDR) strategy.

Usage:
    python -m backtest.mdr                     # grid search, IS/OOS report
    python -m backtest.mdr --days 365          # custom lookback
    python -m backtest.mdr --top 10            # show top N results

Grid searches over:
  MDR_MIN_EXTREME_PCT, MDR_MAX_EXTREME_PCT, MDR_STOP_PCT,
  MDR_WINDOW_START_HOUR, MDR_WINDOW_END_HOUR,
  MDR_TARGET_FRACTION, MDR_EXIT_HOUR

Validation: first 70% of sessions in-sample, last 30% out-of-sample; combo
chosen on in-sample Sharpe only (>= 30 IS trades), OOS printed beside it.

Position sizing: 100% of available equity scaled by strength (50-100%).
Fills: next-bar OPEN for signals and time exits; stops/targets intrabar with
high/low (gap-through at the open, stop before target); session end flattened
at the last bar's close.  Costs: see backtest/fills.py (CostModel).
"""
import argparse
import itertools
import logging
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytz
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from algo.midday_reversal_strategy import MidDayReversalStrategy
from backtest.engine import group_sessions, run_intraday, session_series
from backtest.fills import STARTING_CASH, Trade
from backtest.grid import evaluate_grid, print_grid_report
from config import config
from core.models import Bar

ET = pytz.timezone("America/New_York")
POSITION_PCT = 1.0


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_bars(days: int) -> list[Bar]:
    client = StockHistoricalDataClient(
        api_key=config.ALPACA_API_KEY,
        secret_key=config.ALPACA_API_SECRET,
    )
    end = datetime.now(timezone.utc) - timedelta(minutes=20)  # free SIP excludes last 15 min
    start = end - timedelta(days=days)

    print(f"Fetching SPY 1-min bars from {start.date()} to {end.date()} ...")
    request = StockBarsRequest(
        symbol_or_symbols=["SPY"],
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
        feed=DataFeed.SIP,
    )
    bar_set = client.get_stock_bars(request)
    raw_bars = bar_set["SPY"]

    bars = []
    for b in raw_bars:
        ts = b.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        bars.append(Bar(
            symbol="SPY",
            open=Decimal(str(b.open)),
            high=Decimal(str(b.high)),
            low=Decimal(str(b.low)),
            close=Decimal(str(b.close)),
            volume=int(b.volume),
            timestamp=ts,
            vwap=Decimal(str(b.vwap)) if b.vwap else None,
        ))

    bars.sort(key=lambda b: b.timestamp)
    num_sessions = len({b.timestamp.astimezone(ET).date() for b in bars})
    print(f"Loaded {len(bars):,} bars across {num_sessions} sessions.\n")
    return bars


# ---------------------------------------------------------------------------
# Config patching
# ---------------------------------------------------------------------------

def _patch_config(min_extreme: float, max_extreme: float, stop_pct: float,
                  window_start: int, window_end: int,
                  target_fraction: float, exit_hour: int) -> None:
    config.MDR_MIN_EXTREME_PCT = min_extreme
    config.MDR_MAX_EXTREME_PCT = max_extreme
    config.MDR_STOP_PCT = stop_pct
    config.MDR_WINDOW_START_HOUR = window_start
    config.MDR_WINDOW_END_HOUR = window_end
    config.MDR_TARGET_FRACTION = target_fraction
    config.MDR_EXIT_HOUR = exit_hour


# ---------------------------------------------------------------------------
# Single backtest run
# ---------------------------------------------------------------------------

def mdr_sizer(signal, ref_price: float, equity: float) -> float:
    pct = POSITION_PCT * max(signal.strength, 0.5)
    return max(round(equity * pct / ref_price, 2), 0.01)


def run_single(sessions, params: dict) -> list[Trade]:
    _patch_config(**params)
    return run_intraday(sessions, {"SPY": [MidDayReversalStrategy()]}, mdr_sizer, STARTING_CASH)


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

PARAM_GRID = {
    "min_extreme":     [0.002, 0.003, 0.004, 0.005, 0.006],
    "max_extreme":     [0.010, 0.012, 0.015, 0.020],
    "stop_pct":        [0.002, 0.003, 0.004, 0.005],
    "window_start":    [11, 12],
    "window_end":      [13, 14, 15],
    "target_fraction": [0.3, 0.5, 0.75, 1.0],
    "exit_hour":       [14, 15],
}


def all_combos() -> list[dict]:
    keys = list(PARAM_GRID)
    return [dict(zip(keys, c)) for c in itertools.product(*PARAM_GRID.values())]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest & optimize MDR strategy")
    parser.add_argument("--days", type=int, default=365,
                        help="Calendar days of 1-min bars to backtest (default 365)")
    parser.add_argument("--top", type=int, default=20,
                        help="Show top N results (default 20)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel worker processes (default min(6, cpu_count-1))")
    parser.add_argument("--debug", action="store_true",
                        help="Enable DEBUG logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING)

    bars = fetch_bars(args.days)
    if not bars:
        print("No bars returned. Check your Alpaca credentials.")
        sys.exit(1)

    sessions = group_sessions(bars)
    dates, opens, closes = session_series(sessions)
    combos = all_combos()
    print(f"Running {len(combos)} parameter combinations ...\n")

    rows = evaluate_grid(combos, lambda p: run_single(sessions, p), dates, closes,
                         workers=args.workers)
    best = print_grid_report("MDR", rows, dates, opens["SPY"], closes["SPY"],
                             list(PARAM_GRID), top_n=args.top)
    if best is not None:
        trades = run_single(sessions, best.params)
        reasons: dict[str, int] = {}
        for t in trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        print("  Exit reasons (chosen combo, full window): " +
              "  ".join(f"{r}={n}" for r, n in sorted(reasons.items())))
        print()
