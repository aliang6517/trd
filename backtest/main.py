"""
Backtest runner — replays 1-minute bars through all strategies.

Usage:
    python -m backtest.main                                # SPY, last 60 days
    python -m backtest.main --days 365                    # 1 year
    python -m backtest.main --days 365 --symbols SPY,TSLA # multi-symbol

Assumptions (see backtest/fills.py and backtest/engine.py):
  - A signal from bar t's close fills at bar t+1's OPEN, never the same bar.
    Oversold Bounce (decides 15:50 ET) is modelled as market-on-close: it
    fills at the session close plus an extra MOC slippage penalty.
  - Stops/targets checked intrabar with high/low (gap-through fills at the
    open; stop beats target when both touch).
  - Costs: $0.01/share/side slippage, $0 commission, FINRA TAF, SEC fee,
    0.3%/yr short borrow (single CostModel in backtest/fills.py).
  - Starting cash: $100,000.  Sizing and portfolio rules mirror live RiskService:
    services/sizing.py size_position() (risk-based, RISK_PER_TRADE_PCT /
    MAX_POSITION_PCT), no opposite-direction entry on a symbol that already has
    a position, and total gross notional <= MAX_GROSS_EXPOSURE_PCT of (realised)
    equity.  Neutral regime multiplier (1.0).
  - Intraday-only strategies are flattened at the session's last-bar close.
  - Reported both combined (shared capital) and per strategy STANDALONE
    (own capital, one position per symbol at a time).
  - Sharpe from a daily equity series incl. flat days, sqrt(252); every report
    includes buy-and-hold of the first symbol over the same window.
"""
import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytz
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from algo.gap_fill_strategy import GapFillStrategy
from algo.midday_reversal_strategy import MidDayReversalStrategy
from algo.momentum_strategy import MomentumStrategy
from algo.orb_strategy import ORBStrategy
from algo.oversold_bounce_strategy import OversoldBounceStrategy
from algo.pm_momentum_strategy import PMmomentumStrategy
from algo.vwap_reversion_strategy import VWAPReversionStrategy
from algo.vwap_trend_strategy import VWAPTrendStrategy
from backtest.engine import PortfolioRules, group_sessions, run_intraday, session_series
from backtest.fills import (STARTING_CASH, Trade, buy_and_hold_metrics,
                            compute_metrics, metrics_line, print_benchmark)
from config import config
from core.models import Bar
from services.sizing import size_position

ET = pytz.timezone("America/New_York")


# ---------------------------------------------------------------------------
# Fetch historical bars
# ---------------------------------------------------------------------------

def fetch_bars(days: int, symbols: list[str] = None) -> list[Bar]:
    if symbols is None:
        symbols = ["SPY"]

    client = StockHistoricalDataClient(
        api_key=config.ALPACA_API_KEY,
        secret_key=config.ALPACA_API_SECRET,
    )
    end = datetime.now(timezone.utc) - timedelta(minutes=20)  # free SIP excludes last 15 min
    start = end - timedelta(days=days)

    print(f"Fetching {','.join(symbols)} 1-min bars from {start.date()} to {end.date()} ...")
    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
        feed=DataFeed.SIP,
    )
    bar_set = client.get_stock_bars(request)

    bars = []
    for symbol in symbols:
        try:
            raw_bars = bar_set[symbol]
        except (KeyError, IndexError):
            print(f"  Warning: no bars returned for {symbol}")
            continue
        for b in raw_bars:
            ts = b.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            bars.append(Bar(
                symbol=symbol,
                open=Decimal(str(b.open)),
                high=Decimal(str(b.high)),
                low=Decimal(str(b.low)),
                close=Decimal(str(b.close)),
                volume=int(b.volume),
                timestamp=ts,
                vwap=Decimal(str(b.vwap)) if b.vwap else None,
            ))

    bars.sort(key=lambda b: b.timestamp)
    sessions = len({(b.symbol, b.timestamp.astimezone(ET).date()) for b in bars})
    print(f"Loaded {len(bars):,} bars across {sessions} symbol-sessions.\n")
    return bars


def fetch_daily_closes(days: int, symbol: str = "SPY", end: datetime | None = None) -> list[float]:
    """
    Fetch daily closes for the 200-day MA warmup in swing strategies.  `end`
    should be the first backtest bar so the warmup never overlaps the replay
    window (otherwise those closes would be double-counted: look-ahead).
    """
    client = StockHistoricalDataClient(
        api_key=config.ALPACA_API_KEY,
        secret_key=config.ALPACA_API_SECRET,
    )
    end = end or datetime.now(timezone.utc) - timedelta(minutes=20)  # free SIP excludes last 15 min
    start = end - timedelta(days=days)

    print(f"Fetching {symbol} daily bars ({days} days) for swing strategy warmup ...")
    request = StockBarsRequest(
        symbol_or_symbols=[symbol],
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        feed=DataFeed.SIP,
    )
    bar_set = client.get_stock_bars(request)

    closes = []
    try:
        for b in bar_set[symbol]:
            closes.append(float(b.close))
    except (KeyError, IndexError):
        print(f"  Warning: no daily bars returned for {symbol}")

    print(f"  Loaded {len(closes)} daily closes for warmup.\n")
    return closes


STRATEGY_NAMES = ["gap_fill", "orb", "momentum", "midday_reversal", "vwap_reversion",
                  "vwap_trend", "pm_momentum", "oversold_bounce"]
# Keep in sync with the strategies enabled in main.py
LIVE_STRATEGY_NAMES = {"gap_fill", "vwap_trend", "pm_momentum", "oversold_bounce"}


def _make_strategies(symbol: str, daily_closes: list[float] | None = None,
                     only: str | None = None) -> list:
    """Create a fresh set of strategy instances targeting a specific symbol."""
    strategies = [
        GapFillStrategy(),
        ORBStrategy(),
        MomentumStrategy(),
        MidDayReversalStrategy(),
        VWAPReversionStrategy(),
        VWAPTrendStrategy(),
        PMmomentumStrategy(),
        OversoldBounceStrategy(daily_closes=daily_closes),
    ]
    # Override the SYMBOL attribute so each strategy processes the right ticker
    for s in strategies:
        s.SYMBOL = symbol
    if only is not None:
        strategies = [s for s in strategies if s.name == only]
    return strategies


# ---------------------------------------------------------------------------
# Core backtest
# ---------------------------------------------------------------------------

def make_sizer():
    """Live-parity sizer: the same size_position() RiskService uses, neutral regime."""
    def sizer(signal, ref_price: float, equity: float, gross_room: float) -> float:
        override = signal.metadata.get("position_pct")
        qty = size_position(
            direction=signal.direction, entry_price=ref_price,
            stop_loss=signal.stop_loss, strength=signal.strength, equity=equity,
            risk_per_trade_pct=config.RISK_PER_TRADE_PCT,
            max_position_pct=config.MAX_POSITION_PCT,
            regime_mult=1,    # no sentiment regime in the backtest
            position_pct_override=override, gross_room=gross_room,
        )
        return float(qty) if qty is not None else 0.0
    return sizer


def make_rules() -> PortfolioRules:
    return PortfolioRules(max_gross_pct=float(config.MAX_GROSS_EXPOSURE_PCT), block_opposite=True)


def run_backtest(sessions, symbols: list[str],
                 daily_closes_by_symbol: dict[str, list[float]],
                 only: str | None = None,
                 include: set[str] | None = None) -> list[Trade]:
    """Combined run (only=None, shared capital) or one strategy standalone.
    include: restrict the combined run to these strategy names."""
    strategies_by_symbol = {
        sym: [s for s in _make_strategies(sym, daily_closes=daily_closes_by_symbol.get(sym), only=only)
              if include is None or s.name in include]
        for sym in symbols
    }
    return run_intraday(sessions, strategies_by_symbol, make_sizer(), STARTING_CASH,
                        rules=make_rules())


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def print_results(sessions, combined: list[Trade], standalone: dict[str, list[Trade]],
                  days: int, symbols: list[str]) -> None:
    dates, opens, closes = session_series(sessions)
    bench_sym = symbols[0]
    bench = buy_and_hold_metrics(dates, opens[bench_sym], closes[bench_sym], STARTING_CASH)

    print(f"{'=' * 110}")
    print(f"  BACKTEST RESULTS - {days} days - {','.join(symbols)} 1-min - risk={config.RISK_PER_TRADE_PCT:.2%}/trade, "
          f"maxpos={config.MAX_POSITION_PCT:.0%}, gross<={config.MAX_GROSS_EXPOSURE_PCT:.0%} - "
          f"{dates[0]} -> {dates[-1]} ({len(dates)} sessions)")
    print(f"{'=' * 110}\n")

    print(f"  Benchmark: buy & hold {bench_sym}  return={bench.return_pct:+.2f}%  "
          f"Sharpe={bench.sharpe:.2f}  maxDD=-{bench.max_dd_pct:.2f}%\n")

    print("  Per strategy, STANDALONE (own $%s capital, one position at a time):" % f"{STARTING_CASH:,.0f}")
    for name in STRATEGY_NAMES:
        tr = standalone.get(name, [])
        m = compute_metrics(tr, dates, closes, STARTING_CASH)
        print(metrics_line(name, m, bench))
    print()

    cm = compute_metrics(combined, dates, closes, STARTING_CASH)
    print("  COMBINED (all strategies, shared capital):")
    print(metrics_line("combined", cm, bench))
    print(f"  Costs paid: slippage=${sum(t.slippage for t in combined):,.2f}  "
          f"fees=${sum(t.fees for t in combined):,.2f}  borrow=${sum(t.borrow for t in combined):,.2f}")
    print()

    # Exit-reason mix per strategy (combined run)
    for name in STRATEGY_NAMES:
        st = [t for t in combined if t.strategy == name]
        if not st:
            continue
        reasons: dict[str, int] = {}
        for t in st:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        print(f"    {name:18s} exits: " + "  ".join(f"{r}={n}" for r, n in sorted(reasons.items())))

    print("\n  Trade log (combined):")
    print(f"  {'date':10s}  {'sym':5s}  {'strat':16s}  {'dir':5s}  {'entry':>8s}  {'exit':>8s}  "
          f"{'qty':>8s}  {'net_pnl':>9s}  reason")
    print(f"  {'-' * 100}")
    for t in sorted(combined, key=lambda t: t.entry_time):
        print(
            f"  {t.entry_time.astimezone(ET).strftime('%Y-%m-%d'):10s}  "
            f"{t.symbol:5s}  {t.strategy:16s}  {t.direction:5s}  "
            f"{t.entry_price:8.2f}  {t.exit_price:8.2f}  "
            f"{t.qty:8.2f}  {t.net_pnl:>+9.2f}  {t.exit_reason}"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest intraday strategies")
    parser.add_argument("--days", type=int, default=60, help="Calendar days to backtest")
    parser.add_argument("--symbols", type=str, default="SPY", help="Comma-separated symbols (default: SPY)")
    parser.add_argument("--strategies", type=str, default="all",
                        help="Comma-separated strategy names for the combined run, 'all', or 'live' (the set enabled in main.py)")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING)

    symbols = [s.strip().upper() for s in args.symbols.split(",")]

    bars = fetch_bars(args.days, symbols)
    if not bars:
        print("No bars returned. Check your Alpaca credentials.")
        sys.exit(1)

    first_bar = bars[0].timestamp.astimezone(ET).replace(hour=0, minute=0, second=0, microsecond=0)
    daily_closes_by_symbol = {sym: fetch_daily_closes(400, sym, end=first_bar) for sym in symbols}
    sessions = group_sessions(bars)

    if args.strategies == "all":
        include = None
    elif args.strategies == "live":
        include = LIVE_STRATEGY_NAMES
    else:
        include = {n.strip() for n in args.strategies.split(",")}
    combined = run_backtest(sessions, symbols, daily_closes_by_symbol, include=include)
    standalone = {name: run_backtest(sessions, symbols, daily_closes_by_symbol, only=name)
                  for name in STRATEGY_NAMES if include is None or name in include}
    print_results(sessions, combined, standalone, args.days, symbols)
