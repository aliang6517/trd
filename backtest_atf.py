"""
Backtest & optimizer for the VWAP Adaptive Trend Following (ATF) strategy.

Usage:
    python backtest_atf.py                     # 1-year backtest, default params
    python backtest_atf.py --optimize          # grid search over key params
    python backtest_atf.py --days 180          # custom lookback

Position sizing is capped at 100% of cash (no margin).
"""
import argparse
import itertools
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytz
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from algo.vwap_trend_strategy import VWAPTrendStrategy
from config import config
from core.models import Bar, OpenPosition

ET = pytz.timezone("America/New_York")
SLIPPAGE_PER_SHARE = 0.01
STARTING_CASH = 100_000.0
MAX_POSITION_PCT = 1.0  # hard cap — no margin


@dataclass
class BacktestTrade:
    strategy: str
    direction: str
    symbol: str
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    qty: int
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
# Data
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
# Backtest engine
# ---------------------------------------------------------------------------

def run_single(bars: list[Bar], position_pct: float, **strategy_kwargs) -> BacktestResult:
    strategy = VWAPTrendStrategy(**strategy_kwargs)
    cash = STARTING_CASH
    trades: list[BacktestTrade] = []

    # Position state
    is_open = False
    direction = ""
    entry_price = 0.0
    qty = 0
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
                        qty=Decimal(qty),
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
                    effective_pct = min(position_pct * max(signal.strength, 0.5), MAX_POSITION_PCT)
                    trade_cash = cash * effective_pct
                    q = max(int(trade_cash / ep), 1)

                    # Enforce no margin
                    max_affordable = int(cash / ep)
                    q = min(q, max_affordable)
                    if q <= 0:
                        # Can't afford a single share — update state anyway
                        strategy.on_bars(bars_by_symbol, open_position=None)
                        continue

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
                # Still need to feed bars to strategy for state updates
                if not is_open:
                    strategy.on_bars(bars_by_symbol, open_position=None)

    return _compute_result(trades, strategy_kwargs)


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
        import math
        mean_daily = sum(pnl_values) / len(pnl_values)
        std_daily = math.sqrt(sum((p - mean_daily) ** 2 for p in pnl_values) / (len(pnl_values) - 1))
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
# Optimizer
# ---------------------------------------------------------------------------

PARAM_GRID = {
    "slope_lookback":       [20, 30, 40],
    "slope_threshold":      [0.0002, 0.0003, 0.0004, 0.0005],
    "min_consistent_bars":  [10, 15, 20],
    "max_sigma":            [1.0, 1.2, 1.5],
    "stop_sigma":           [0.8, 1.0, 1.2],
}


def run_optimization(bars: list[Bar], position_pct: float) -> list[BacktestResult]:
    keys = list(PARAM_GRID.keys())
    values = list(PARAM_GRID.values())
    combos = list(itertools.product(*values))

    print(f"Running {len(combos)} parameter combinations ...\n")
    results: list[BacktestResult] = []

    for idx, combo in enumerate(combos):
        kwargs = dict(zip(keys, combo))
        result = run_single(bars, position_pct, **kwargs)
        results.append(result)

        if (idx + 1) % 50 == 0 or idx == len(combos) - 1:
            print(f"  [{idx + 1}/{len(combos)}] completed")

    results.sort(key=lambda r: r.sharpe, reverse=True)
    return results


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_single_result(r: BacktestResult, days: int, position_pct: float, verbose: bool = True) -> None:
    print(f"{'=' * 68}")
    print(f"  ATF BACKTEST — {days} days — SPY 1-min — pos={position_pct:.0%} (no margin)")
    print(f"{'=' * 68}\n")

    if r.params:
        print("  Parameters:")
        for k, v in r.params.items():
            print(f"    {k:25s} = {v}")
        print()

    print(f"  Trades    : {r.num_trades}")
    if r.num_trades == 0:
        print("  No trades executed.\n")
        return

    wins = len([t for t in r.trades if t.net_pnl > 0])
    losses = r.num_trades - wins
    print(f"  Win/Loss  : {wins}W / {losses}L  ({r.win_rate:.1f}%)")
    print(f"  Net P&L   : ${r.net_pnl:+,.2f}  ({r.net_pnl / STARTING_CASH * 100:+.2f}%)")
    print(f"  Avg Win   : ${r.avg_win:+,.2f}")
    print(f"  Avg Loss  : ${r.avg_loss:+,.2f}")
    print(f"  Profit F  : {r.profit_factor:.2f}")
    print(f"  Sharpe    : {r.sharpe:.2f}")
    print(f"  Max DD    : -{r.max_drawdown_pct:.2f}%")
    print(f"  Exits     : {', '.join(f'{k}={v}' for k, v in sorted(r.exit_reasons.items()))}")
    print()

    if verbose:
        print(f"  Trade log:")
        print(f"  {'date':10s}  {'dir':5s}  {'str':4s}  {'entry':>8s}  {'exit':>8s}  {'qty':>5s}  {'net_pnl':>9s}  {'reason'}")
        print(f"  {'-' * 75}")
        for t in sorted(r.trades, key=lambda t: t.entry_time):
            et_entry = t.entry_time.astimezone(ET)
            print(
                f"  {et_entry.strftime('%Y-%m-%d'):10s}  "
                f"{t.direction:5s}  {t.strength:.2f}  "
                f"{t.entry_price:8.4f}  {t.exit_price:8.4f}  "
                f"{t.qty:5d}  {t.net_pnl:>+9.2f}  {t.exit_reason}"
            )
        print()


def print_optimization_results(results: list[BacktestResult], top_n: int = 10) -> None:
    print(f"\n{'=' * 90}")
    print(f"  OPTIMIZATION RESULTS — top {top_n} by Sharpe ratio")
    print(f"{'=' * 90}\n")

    header = (
        f"  {'#':>3s}  {'Sharpe':>6s}  {'Net P&L':>10s}  {'Trades':>6s}  "
        f"{'WinR%':>5s}  {'PF':>5s}  {'MaxDD%':>6s}  "
        f"{'SlopeLB':>7s}  {'Thresh':>7s}  {'Consist':>7s}  {'MaxSig':>6s}  {'StopSig':>7s}"
    )
    print(header)
    print(f"  {'-' * (len(header) - 2)}")

    for i, r in enumerate(results[:top_n]):
        p = r.params
        print(
            f"  {i + 1:3d}  {r.sharpe:6.2f}  ${r.net_pnl:>+9,.0f}  {r.num_trades:6d}  "
            f"{r.win_rate:5.1f}  {r.profit_factor:5.2f}  {r.max_drawdown_pct:6.2f}  "
            f"{p.get('slope_lookback', ''):>7}  {p.get('slope_threshold', ''):>7}  "
            f"{p.get('min_consistent_bars', ''):>7}  {p.get('max_sigma', ''):>6}  "
            f"{p.get('stop_sigma', ''):>7}"
        )

    print()

    # Print worst results too for context
    print(f"  Bottom 3:")
    for r in results[-3:]:
        p = r.params
        print(
            f"       {r.sharpe:6.2f}  ${r.net_pnl:>+9,.0f}  {r.num_trades:6d}  "
            f"{r.win_rate:5.1f}  {r.profit_factor:5.2f}  {r.max_drawdown_pct:6.2f}  "
            f"{p.get('slope_lookback', ''):>7}  {p.get('slope_threshold', ''):>7}  "
            f"{p.get('min_consistent_bars', ''):>7}  {p.get('max_sigma', ''):>6}  "
            f"{p.get('stop_sigma', ''):>7}"
        )
    print()

    # Best params summary
    best = results[0]
    print(f"  Best parameters (Sharpe={best.sharpe:.2f}, PnL=${best.net_pnl:+,.2f}):")
    for k, v in best.params.items():
        print(f"    {k} = {v}")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest ATF (VWAP Trend) strategy")
    parser.add_argument("--days", type=int, default=365, help="Calendar days to backtest (default 365)")
    parser.add_argument("--pos", type=float, default=0.20, help="Max position size fraction of cash (default 0.20, capped at 1.0)")
    parser.add_argument("--optimize", action="store_true", help="Run grid search over parameters")
    parser.add_argument("--top", type=int, default=10, help="Show top N results in optimization (default 10)")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING)

    position_pct = min(args.pos, MAX_POSITION_PCT)

    bars = fetch_bars(args.days)
    if not bars:
        print("No bars returned. Check your Alpaca credentials.")
        sys.exit(1)

    if args.optimize:
        results = run_optimization(bars, position_pct)
        print_optimization_results(results, top_n=args.top)

        # Also show detailed results for the best
        if results and results[0].num_trades > 0:
            print("\n--- Detailed results for best parameter set ---\n")
            print_single_result(results[0], args.days, position_pct)
    else:
        result = run_single(bars, position_pct)
        print_single_result(result, args.days, position_pct)
