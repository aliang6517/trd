"""
Backtest & grid-search optimizer for the Oversold Bounce (OSB) strategy.

Usage:
    python -m backtest.osb                     # grid search, IS/OOS report
    python -m backtest.osb --days 365          # custom lookback
    python -m backtest.osb --top 10            # show top N results
    python -m backtest.osb --debug             # enable DEBUG logging

Grid searches over:
  RSI_ENTRY, RSI_EXIT, MAX_HOLD_DAYS, RSI_PERIOD, MA_PERIOD

Validation: first 70% of sessions in-sample, last 30% out-of-sample; the combo
is chosen on in-sample Sharpe only (>= 30 IS trades) and its OOS stats are
printed beside the IS ones (backtest/grid.py).

Position sizing: 30% of available equity, long only, no margin.
Fills (backtest/engine.py, backtest/fills.py): OSB decides at 15:50 ET, so it is
modelled as MARKET-ON-CLOSE: entries and strategy exits fill at that session's
close plus slippage and an extra MOC penalty (assumption: the 15:50 decision
beats the MOC cut-off and executes at the official close).  The 5% hard stop is
checked intrabar with high/low (gap-through fills at the open).
Costs: $0.01/share/side slippage, FINRA TAF, SEC fee (CostModel in fills.py).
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

from algo.oversold_bounce_strategy import OversoldBounceStrategy
from backtest.engine import group_sessions, run_intraday, session_series
from backtest.fills import STARTING_CASH, Trade, compute_metrics, metrics_line
from backtest.grid import evaluate_grid, print_grid_report
from config import config
from core.models import Bar

ET = pytz.timezone("America/New_York")
POSITION_PCT = 0.30


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_bars(days: int) -> list[Bar]:
    """Fetch SPY 1-min bars for the backtest period."""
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


def fetch_daily_closes(days: int, end: datetime | None = None) -> list[float]:
    """
    Fetch SPY daily closes for MA warmup.  `end` = first replay bar so warmup
    closes never overlap the replay window (no double counting / look-ahead).
    """
    client = StockHistoricalDataClient(
        api_key=config.ALPACA_API_KEY,
        secret_key=config.ALPACA_API_SECRET,
    )
    end = end or datetime.now(timezone.utc) - timedelta(minutes=20)  # free SIP excludes last 15 min
    start = end - timedelta(days=days)

    print(f"Fetching SPY daily bars ({days} days) for MA warmup ...")
    request = StockBarsRequest(
        symbol_or_symbols=["SPY"],
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        feed=DataFeed.SIP,
    )
    bar_set = client.get_stock_bars(request)

    closes = []
    try:
        for b in bar_set["SPY"]:
            closes.append(float(b.close))
    except (KeyError, IndexError):
        print("  Warning: no daily bars returned for SPY")

    print(f"  Loaded {len(closes)} daily closes for warmup.\n")
    return closes


# ---------------------------------------------------------------------------
# Config patching helper
# ---------------------------------------------------------------------------

def _patch_config(rsi_period: int, rsi_entry: float, rsi_exit: float,
                  ma_period: int, max_hold_days: int) -> None:
    """Monkey-patch the global config for a single backtest run."""
    config.OSB_RSI_PERIOD = rsi_period
    config.OSB_RSI_ENTRY = rsi_entry
    config.OSB_RSI_EXIT = rsi_exit
    config.OSB_MA_PERIOD = ma_period
    config.OSB_MAX_HOLD_DAYS = max_hold_days


# ---------------------------------------------------------------------------
# Single backtest run
# ---------------------------------------------------------------------------

def osb_sizer(signal, ref_price: float, equity: float) -> float:
    """30% of available equity, whole shares, never more than affordable."""
    qty = max(int(equity * POSITION_PCT / ref_price), 1)
    return float(min(qty, int(equity / ref_price)))


def run_single(sessions, daily_closes: list[float], params: dict) -> list[Trade]:
    """Run OSB with specific parameters over the grouped sessions."""
    _patch_config(params["rsi_period"], params["rsi_entry"], params["rsi_exit"],
                  params["ma_period"], params["max_hold_days"])
    strategy = OversoldBounceStrategy(daily_closes=daily_closes)
    return run_intraday(sessions, {"SPY": [strategy]}, osb_sizer, STARTING_CASH)


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

PARAM_GRID = {
    "rsi_entry":     [5, 10, 15, 20, 25, 30],
    "rsi_exit":      [40, 50, 55, 60, 65, 70],
    "max_hold_days": [1, 2, 3, 5],
    "rsi_period":    [2, 3],
    "ma_period":     [50, 100, 200],
}


def all_combos() -> list[dict]:
    keys = list(PARAM_GRID)
    return [dict(zip(keys, c)) for c in itertools.product(*PARAM_GRID.values())]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest & optimize OSB strategy")
    parser.add_argument("--days", type=int, default=365,
                        help="Calendar days of 1-min bars to backtest (default 365)")
    parser.add_argument("--warmup", type=int, default=400,
                        help="Calendar days of daily closes for MA warmup (default 400)")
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

    first_bar = bars[0].timestamp.astimezone(ET).replace(hour=0, minute=0, second=0, microsecond=0)
    daily_closes = fetch_daily_closes(args.warmup, end=first_bar)
    if not daily_closes:
        print("No daily closes returned. Check your Alpaca credentials.")
        sys.exit(1)

    sessions = group_sessions(bars)
    dates, opens, closes = session_series(sessions)
    combos = all_combos()
    print(f"Running {len(combos)} parameter combinations ...\n")

    rows = evaluate_grid(combos, lambda p: run_single(sessions, daily_closes, p),
                         dates, closes, workers=args.workers)
    best = print_grid_report("OSB", rows, dates, opens["SPY"], closes["SPY"],
                             list(PARAM_GRID), top_n=args.top)

    if best is not None:
        trades = run_single(sessions, daily_closes, best.params)
        print(f"  Exit reasons (chosen combo, full window):")
        reasons: dict[str, int] = {}
        for t in trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        for r, n in sorted(reasons.items()):
            print(f"    {r}: {n}")
        print()
