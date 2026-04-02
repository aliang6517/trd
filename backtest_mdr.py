"""
Backtest & grid-search optimizer for the Midday Reversal (MDR) strategy.

Usage:
    python backtest_mdr.py                     # grid search, top 20 by Sharpe
    python backtest_mdr.py --days 365          # custom lookback
    python backtest_mdr.py --top 10            # show top N results

Grid searches over:
  MDR_MIN_EXTREME_PCT, MDR_MAX_EXTREME_PCT, MDR_STOP_PCT,
  MDR_WINDOW_START_HOUR, MDR_WINDOW_END_HOUR,
  MDR_TARGET_FRACTION, MDR_EXIT_HOUR

Position sizing: 100% of cash scaled by strength (50-100%).
Slippage: $0.01/share round trip.
"""
import argparse
import itertools
import logging
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytz
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from algo.midday_reversal_strategy import MidDayReversalStrategy
from config import config
from core.models import Bar, OpenPosition

ET = pytz.timezone("America/New_York")
SLIPPAGE_PER_SHARE = 0.01
STARTING_CASH = 100_000.0
POSITION_PCT = 1.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class BacktestTrade:
    strategy: str
    direction: str
    symbol: str
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    qty: float
    strength: float
    exit_reason: str
    gross_pnl: float
    slippage: float

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.slippage


@dataclass
class BacktestResult:
    params: dict
    trades: list
    net_pnl: float
    win_rate: float
    num_trades: int
    avg_win: float
    avg_loss: float
    max_drawdown_pct: float
    sharpe: float
    profit_factor: float
    exit_reasons: dict


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_bars(days: int) -> list[Bar]:
    client = StockHistoricalDataClient(
        api_key=config.ALPACA_API_KEY,
        secret_key=config.ALPACA_API_SECRET,
    )
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    print(f"Fetching SPY 1-min bars from {start.date()} to {end.date()} ...")
    request = StockBarsRequest(
        symbol_or_symbols=["SPY"],
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
        feed=DataFeed.IEX,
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

def run_single(bars: list[Bar], params: dict) -> BacktestResult:
    _patch_config(**params)

    strategy = MidDayReversalStrategy()
    cash = STARTING_CASH
    trades: list[BacktestTrade] = []

    is_open = False
    direction = ""
    entry_price = 0.0
    qty = 0.0
    strength = 0.0
    stop_loss = 0.0
    take_profit = 0.0
    entry_time = None
    trade_id = ""

    sessions: dict = {}
    for bar in bars:
        d = bar.timestamp.astimezone(ET).date()
        sessions.setdefault(d, []).append(bar)

    sorted_sessions = sorted(sessions.items())
    last_session_date = sorted_sessions[-1][0]

    for session_date, session_bars in sorted_sessions:
        session_bars.sort(key=lambda b: b.timestamp)
        is_last_session = (session_date == last_session_date)

        for i, bar in enumerate(session_bars):
            bars_by_symbol = {"SPY": bar}
            is_last_bar = (i == len(session_bars) - 1)

            # --- Exit check ---
            if is_open:
                exit_reason = None

                if is_last_bar:
                    exit_reason = "session_end"
                else:
                    pos = OpenPosition(
                        symbol="SPY",
                        direction=direction,
                        qty=Decimal(str(qty)),
                        entry_price=Decimal(str(entry_price)),
                        stop_loss=Decimal(str(stop_loss)),
                        take_profit=Decimal(str(take_profit)),
                        opened_at=entry_time,
                        strategy=strategy.name,
                        trade_id=trade_id,
                    )
                    exit_reason = strategy.check_exit(bars_by_symbol, pos)

                if exit_reason:
                    exit_price = float(bar.close)

                    if direction == "long":
                        gross_pnl = (exit_price - entry_price) * qty
                        cash += exit_price * qty
                    else:
                        gross_pnl = (entry_price - exit_price) * qty
                    slippage = SLIPPAGE_PER_SHARE * qty * 2
                    cash -= slippage

                    trades.append(BacktestTrade(
                        strategy=strategy.name,
                        direction=direction,
                        symbol="SPY",
                        entry_time=entry_time,
                        exit_time=bar.timestamp,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        qty=qty,
                        strength=strength,
                        exit_reason=exit_reason,
                        gross_pnl=gross_pnl,
                        slippage=slippage,
                    ))
                    is_open = False

            # --- Entry check ---
            if not is_open and not is_last_bar:
                signal = strategy.on_bars(bars_by_symbol, open_position=None)
                if signal is not None:
                    ep = float(bar.close)
                    effective_pct = POSITION_PCT * max(signal.strength, 0.5)
                    trade_cash = cash * effective_pct
                    q = max(round(trade_cash / ep, 2), 0.01)

                    if signal.direction == "long":
                        cash -= ep * q

                    is_open = True
                    direction = signal.direction
                    entry_price = ep
                    qty = q
                    strength = signal.strength
                    stop_loss = float(signal.stop_loss)
                    take_profit = float(signal.take_profit)
                    entry_time = bar.timestamp
                    trade_id = str(bar.timestamp.timestamp())
            else:
                if not is_open:
                    strategy.on_bars(bars_by_symbol, open_position=None)

    return _compute_result(trades, params)


# ---------------------------------------------------------------------------
# Compute metrics
# ---------------------------------------------------------------------------

def _compute_result(trades: list[BacktestTrade], params: dict) -> BacktestResult:
    if not trades:
        return BacktestResult(
            params=params, trades=trades, net_pnl=0, win_rate=0,
            num_trades=0, avg_win=0, avg_loss=0, max_drawdown_pct=0,
            sharpe=0, profit_factor=0, exit_reasons={},
        )

    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    net_pnl = sum(t.net_pnl for t in trades)
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    avg_win = sum(t.net_pnl for t in wins) / len(wins) if wins else 0
    avg_loss = sum(t.net_pnl for t in losses) / len(losses) if losses else 0
    total_wins = sum(t.net_pnl for t in wins)
    total_losses = abs(sum(t.net_pnl for t in losses))
    profit_factor = total_wins / total_losses if total_losses > 0 else float("inf")

    # Max drawdown
    equity = STARTING_CASH
    peak = STARTING_CASH
    max_dd = 0.0
    for t in sorted(trades, key=lambda t: t.exit_time):
        equity += t.net_pnl
        peak = max(peak, equity)
        dd = (peak - equity) / peak * 100
        max_dd = max(max_dd, dd)

    # Sharpe (annualized from daily P&L)
    daily_pnl: dict[str, float] = {}
    for t in trades:
        d = t.exit_time.astimezone(ET).strftime("%Y-%m-%d")
        daily_pnl[d] = daily_pnl.get(d, 0) + t.net_pnl
    pnl_values = list(daily_pnl.values())
    if len(pnl_values) > 1:
        mean_daily = sum(pnl_values) / len(pnl_values)
        std_daily = math.sqrt(
            sum((p - mean_daily) ** 2 for p in pnl_values) / (len(pnl_values) - 1)
        )
        sharpe = (mean_daily / std_daily) * math.sqrt(252) if std_daily > 0 else 0
    else:
        sharpe = 0

    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

    return BacktestResult(
        params=params, trades=trades, net_pnl=net_pnl, win_rate=win_rate,
        num_trades=len(trades), avg_win=avg_win, avg_loss=avg_loss,
        max_drawdown_pct=max_dd, sharpe=sharpe, profit_factor=profit_factor,
        exit_reasons=reasons,
    )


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


def run_optimization(bars: list[Bar]) -> list[BacktestResult]:
    keys = list(PARAM_GRID.keys())
    values = list(PARAM_GRID.values())
    combos = list(itertools.product(*values))

    print(f"Running {len(combos)} parameter combinations ...\n")
    results: list[BacktestResult] = []

    for idx, combo in enumerate(combos):
        kwargs = dict(zip(keys, combo))
        result = run_single(bars, kwargs)
        results.append(result)

        if (idx + 1) % 100 == 0 or idx == len(combos) - 1:
            print(f"  [{idx + 1}/{len(combos)}] completed")

    results.sort(key=lambda r: r.sharpe, reverse=True)
    return results


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_optimization_results(results: list[BacktestResult], top_n: int = 20) -> None:
    print(f"\n{'=' * 120}")
    print(f"  MDR OPTIMIZATION RESULTS — top {top_n} by Sharpe ratio")
    print(f"{'=' * 120}\n")

    header = (
        f"  {'#':>3s}  {'Sharpe':>6s}  {'Net P&L':>10s}  {'Trades':>6s}  "
        f"{'WinR%':>5s}  {'PF':>5s}  {'MaxDD%':>6s}  {'AvgWin':>8s}  {'AvgLoss':>8s}  "
        f"{'MinExt':>6s}  {'MaxExt':>6s}  {'Stop':>5s}  {'WinSt':>5s}  {'WinEn':>5s}  {'TgtFr':>5s}  {'Exit':>4s}"
    )
    print(header)
    print(f"  {'-' * (len(header) - 2)}")

    for i, r in enumerate(results[:top_n]):
        p = r.params
        print(
            f"  {i + 1:3d}  {r.sharpe:6.2f}  ${r.net_pnl:>+9,.0f}  {r.num_trades:6d}  "
            f"{r.win_rate:5.1f}  {r.profit_factor:5.2f}  {r.max_drawdown_pct:6.2f}  "
            f"${r.avg_win:>+7,.0f}  ${r.avg_loss:>+7,.0f}  "
            f"{p['min_extreme']:6.3f}  {p['max_extreme']:6.3f}  {p['stop_pct']:5.3f}  "
            f"{p['window_start']:>5}  {p['window_end']:>5}  {p['target_fraction']:5.2f}  {p['exit_hour']:>4}"
        )

    print()

    # Bottom 3
    print(f"  Bottom 3:")
    for r in results[-3:]:
        p = r.params
        print(
            f"       {r.sharpe:6.2f}  ${r.net_pnl:>+9,.0f}  {r.num_trades:6d}  "
            f"{r.win_rate:5.1f}  {r.profit_factor:5.2f}  {r.max_drawdown_pct:6.2f}  "
            f"${r.avg_win:>+7,.0f}  ${r.avg_loss:>+7,.0f}  "
            f"{p['min_extreme']:6.3f}  {p['max_extreme']:6.3f}  {p['stop_pct']:5.3f}  "
            f"{p['window_start']:>5}  {p['window_end']:>5}  {p['target_fraction']:5.2f}  {p['exit_hour']:>4}"
        )
    print()

    # Best params summary
    best = results[0]
    print(f"  Best parameters (Sharpe={best.sharpe:.2f}, PnL=${best.net_pnl:+,.2f}):")
    for k, v in best.params.items():
        print(f"    {k} = {v}")
    print()

    # Exit reason breakdown for best
    if best.exit_reasons:
        print(f"  Exit reasons (best combo):")
        for reason, count in sorted(best.exit_reasons.items()):
            print(f"    {reason}: {count}")
        print()

    # Trade log for best
    if best.trades:
        print(f"  Trade log (best combo):")
        print(f"  {'date':10s}  {'dir':5s}  {'entry':>8s}  {'exit':>8s}  {'qty':>8s}  {'net_pnl':>9s}  reason")
        print(f"  {'-' * 75}")
        for t in sorted(best.trades, key=lambda t: t.entry_time):
            et_entry = t.entry_time.astimezone(ET)
            print(
                f"  {et_entry.strftime('%Y-%m-%d'):10s}  {t.direction:5s}  "
                f"{t.entry_price:8.2f}  {t.exit_price:8.2f}  "
                f"{t.qty:8.2f}  {t.net_pnl:>+9.2f}  {t.exit_reason}"
            )
        print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest & optimize MDR strategy")
    parser.add_argument("--days", type=int, default=365,
                        help="Calendar days of 1-min bars to backtest (default 365)")
    parser.add_argument("--top", type=int, default=20,
                        help="Show top N results (default 20)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable DEBUG logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING)

    bars = fetch_bars(args.days)
    if not bars:
        print("No bars returned. Check your Alpaca credentials.")
        sys.exit(1)

    results = run_optimization(bars)
    print_optimization_results(results, top_n=args.top)
