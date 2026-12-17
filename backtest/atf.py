"""
Backtest & optimizer for the VWAP Adaptive Trend Following (ATF) strategy.

Usage:
    python -m backtest.atf                     # 1-year backtest, default params
    python -m backtest.atf --optimize          # grid search (70/30 IS/OOS)
    python -m backtest.atf --days 180          # custom lookback

Position sizing is capped at 100% of available equity (no margin).
Fills: next-bar OPEN for signals and time exits; stops intrabar with high/low
(gap-through at the open); session end flattened at the last bar's close.
Costs: see backtest/fills.py (CostModel).  Every report includes buy & hold SPY.
Grid search: first 70% of sessions in-sample, last 30% out-of-sample; combo
chosen on in-sample Sharpe only (>= 30 IS trades).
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

from algo.vwap_trend_strategy import VWAPTrendStrategy
from backtest.engine import group_sessions, run_intraday, session_series
from backtest.fills import (STARTING_CASH, Trade, buy_and_hold_metrics,
                            compute_metrics, metrics_line, print_benchmark)
from backtest.grid import evaluate_grid, print_grid_report
from config import config
from core.models import Bar

ET = pytz.timezone("America/New_York")
MAX_POSITION_PCT = 1.0  # hard cap — no margin


# ---------------------------------------------------------------------------
# Data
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
# Backtest
# ---------------------------------------------------------------------------

def make_sizer(position_pct: float):
    def sizer(signal, ref_price: float, equity: float) -> float:
        effective_pct = min(position_pct * max(signal.strength, 0.5), MAX_POSITION_PCT)
        qty = max(int(equity * effective_pct / ref_price), 1)
        return float(min(qty, int(equity / ref_price)))   # no margin
    return sizer


def run_single(sessions, position_pct: float, **strategy_kwargs) -> list[Trade]:
    strategy = VWAPTrendStrategy(**strategy_kwargs)
    return run_intraday(sessions, {"SPY": [strategy]}, make_sizer(position_pct), STARTING_CASH)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

PARAM_GRID = {
    "slope_lookback":       [20, 30, 40],
    "slope_threshold":      [0.0002, 0.0003, 0.0004, 0.0005],
    "min_consistent_bars":  [10, 15, 20],
    "max_sigma":            [1.0, 1.2, 1.5],
    "stop_sigma":           [0.8, 1.0, 1.2],
}


def all_combos() -> list[dict]:
    keys = list(PARAM_GRID)
    return [dict(zip(keys, c)) for c in itertools.product(*PARAM_GRID.values())]


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_single_result(trades: list[Trade], sessions, days: int, position_pct: float,
                        params: dict, verbose: bool = True) -> None:
    dates, opens, closes = session_series(sessions)
    m = compute_metrics(trades, dates, closes, STARTING_CASH)
    bench = buy_and_hold_metrics(dates, opens["SPY"], closes["SPY"], STARTING_CASH)

    print(f"{'=' * 100}")
    print(f"  ATF BACKTEST - {days} days - SPY 1-min - pos={position_pct:.0%} (no margin) - "
          f"{dates[0]} -> {dates[-1]}")
    print(f"{'=' * 100}\n")
    if params:
        print("  Parameters:")
        for k, v in params.items():
            print(f"    {k:25s} = {v}")
        print()
    print(metrics_line("ATF", m, bench))
    print_benchmark(bench)
    print(f"  Costs paid: slippage=${sum(t.slippage for t in trades):,.2f}  "
          f"fees=${sum(t.fees for t in trades):,.2f}  borrow=${sum(t.borrow for t in trades):,.2f}")
    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
    print(f"  Exits     : {', '.join(f'{k}={v}' for k, v in sorted(reasons.items()))}\n")

    if verbose and trades:
        print("  Trade log:")
        print(f"  {'date':10s}  {'dir':5s}  {'str':4s}  {'entry':>8s}  {'exit':>8s}  {'qty':>5s}  {'net_pnl':>9s}  reason")
        print(f"  {'-' * 75}")
        for t in sorted(trades, key=lambda t: t.entry_time):
            print(
                f"  {t.entry_time.astimezone(ET).strftime('%Y-%m-%d'):10s}  "
                f"{t.direction:5s}  {t.strength:.2f}  "
                f"{t.entry_price:8.4f}  {t.exit_price:8.4f}  "
                f"{t.qty:5.0f}  {t.net_pnl:>+9.2f}  {t.exit_reason}"
            )
        print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest ATF (VWAP Trend) strategy")
    parser.add_argument("--days", type=int, default=365, help="Calendar days to backtest (default 365)")
    parser.add_argument("--pos", type=float, default=0.20, help="Max position size fraction of equity (default 0.20, capped at 1.0)")
    parser.add_argument("--optimize", action="store_true", help="Run grid search over parameters")
    parser.add_argument("--top", type=int, default=10, help="Show top N results in optimization (default 10)")
    parser.add_argument("--workers", type=int, default=None, help="Parallel worker processes (default min(6, cpu_count-1))")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING)

    position_pct = min(args.pos, MAX_POSITION_PCT)

    bars = fetch_bars(args.days)
    if not bars:
        print("No bars returned. Check your Alpaca credentials.")
        sys.exit(1)

    sessions = group_sessions(bars)
    dates, opens, closes = session_series(sessions)

    if args.optimize:
        combos = all_combos()
        print(f"Running {len(combos)} parameter combinations ...\n")
        rows = evaluate_grid(combos, lambda p: run_single(sessions, position_pct, **p),
                             dates, closes, workers=args.workers)
        best = print_grid_report("ATF", rows, dates, opens["SPY"], closes["SPY"],
                                 list(PARAM_GRID), top_n=args.top)
        if best is not None:
            print("\n--- Detailed results for chosen parameter set (full window) ---\n")
            trades = run_single(sessions, position_pct, **best.params)
            print_single_result(trades, sessions, args.days, position_pct, best.params, verbose=False)
    else:
        trades = run_single(sessions, position_pct)
        print_single_result(trades, sessions, args.days, position_pct, {})
