"""
Backtest runner — replays 1-minute bars through all strategies.

Usage:
    python -m backtest.main                                # SPY, last 60 days
    python -m backtest.main --days 365 --pos 1.0          # 1 year, 100% position
    python -m backtest.main --days 365 --symbols SPY,TSLA # multi-symbol

Assumptions:
  - Fill at bar close (slightly optimistic vs real execution)
  - $0.01/share slippage per leg (round-trip = $0.02/share)
  - Starting cash: $100,000
  - Each strategy+symbol combo has independent position state
  - Open positions force-closed at last bar of each session
"""
import argparse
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

from algo.gap_fill_strategy import GapFillStrategy
from algo.midday_reversal_strategy import MidDayReversalStrategy
from algo.momentum_strategy import MomentumStrategy
from algo.orb_strategy import ORBStrategy
from algo.oversold_bounce_strategy import OversoldBounceStrategy
from algo.pm_momentum_strategy import PMmomentumStrategy
from algo.vwap_reversion_strategy import VWAPReversionStrategy
from algo.vwap_trend_strategy import VWAPTrendStrategy
from config import config
from core.models import Bar, OpenPosition

ET = pytz.timezone("America/New_York")
SLIPPAGE_PER_SHARE = 0.01
STARTING_CASH = 100_000.0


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
    qty: int
    strength: float
    exit_reason: str
    gross_pnl: float
    slippage: float

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.slippage


@dataclass
class StrategyState:
    """Tracks open position for a single strategy."""
    open: bool = False
    direction: str = ""
    entry_price: float = 0.0
    qty: float = 0
    strength: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    entry_time: datetime = field(default_factory=datetime.utcnow)
    trade_id: str = ""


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
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    print(f"Fetching {','.join(symbols)} 1-min bars from {start.date()} to {end.date()} ...")
    request = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
        feed=DataFeed.IEX,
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


def fetch_daily_closes(days: int, symbol: str = "SPY") -> list[float]:
    """Fetch daily closes for the 200-day MA warmup in swing strategies."""
    client = StockHistoricalDataClient(
        api_key=config.ALPACA_API_KEY,
        secret_key=config.ALPACA_API_SECRET,
    )
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    print(f"Fetching {symbol} daily bars ({days} days) for swing strategy warmup ...")
    request = StockBarsRequest(
        symbol_or_symbols=[symbol],
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        feed=DataFeed.IEX,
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


def _make_strategies(symbol: str, daily_closes: list[float] | None = None) -> list:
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
    return strategies


# ---------------------------------------------------------------------------
# Core backtest loop
# ---------------------------------------------------------------------------

def run_backtest(bars: list[Bar], position_pct: float, symbols: list[str] = None) -> list[BacktestTrade]:
    if symbols is None:
        symbols = ["SPY"]

    # Fetch daily closes for swing strategy warmup (200-day MA)
    daily_closes_by_symbol: dict[str, list[float]] = {}
    for symbol in symbols:
        daily_closes_by_symbol[symbol] = fetch_daily_closes(400, symbol)

    # Create independent strategy instances and state per symbol
    strategies_by_symbol: dict[str, list] = {}
    states: dict[str, StrategyState] = {}
    for symbol in symbols:
        strats = _make_strategies(symbol, daily_closes=daily_closes_by_symbol.get(symbol))
        strategies_by_symbol[symbol] = strats
        for s in strats:
            state_key = f"{s.name}:{symbol}"
            states[state_key] = StrategyState()

    cash = STARTING_CASH
    trades: list[BacktestTrade] = []

    # Group bars by (symbol, session_date)
    sessions: dict[tuple[str, any], list[Bar]] = {}
    for bar in bars:
        d = bar.timestamp.astimezone(ET).date()
        sessions.setdefault((bar.symbol, d), []).append(bar)

    # Get all unique session dates
    all_dates = sorted({d for (_, d) in sessions.keys()})
    last_date = all_dates[-1]

    for session_date in all_dates:
        is_last_session = (session_date == last_date)

        for symbol in symbols:
            session_bars = sessions.get((symbol, session_date), [])
            if not session_bars:
                continue
            session_bars.sort(key=lambda b: b.timestamp)
            strats = strategies_by_symbol[symbol]

            for i, bar in enumerate(session_bars):
                bars_by_symbol = {symbol: bar}
                is_last_bar = (i == len(session_bars) - 1)

                for strategy in strats:
                    state_key = f"{strategy.name}:{symbol}"
                    st = states[state_key]

                    # --- Exit check ---
                    if st.open:
                        exit_reason = None

                        if is_last_bar and (not getattr(strategy, "allow_overnight", False) or is_last_session):
                            exit_reason = "session_end"
                        else:
                            pos = OpenPosition(
                                symbol=symbol,
                                direction=st.direction,
                                qty=Decimal(st.qty),
                                entry_price=Decimal(str(st.entry_price)),
                                stop_loss=Decimal(str(st.stop_loss)),
                                take_profit=Decimal(str(st.take_profit)),
                                opened_at=st.entry_time,
                                strategy=strategy.name,
                                trade_id=st.trade_id,
                            )
                            exit_reason = strategy.check_exit(bars_by_symbol, pos)

                        if exit_reason:
                            exit_price = float(bar.close)
                            qty = st.qty

                            if st.direction == "long":
                                gross_pnl = (exit_price - st.entry_price) * qty
                                cash += exit_price * qty
                            else:
                                gross_pnl = (st.entry_price - exit_price) * qty
                            slippage = SLIPPAGE_PER_SHARE * qty * 2
                            cash -= slippage

                            trades.append(BacktestTrade(
                                strategy=strategy.name,
                                direction=st.direction,
                                symbol=symbol,
                                entry_time=st.entry_time,
                                exit_time=bar.timestamp,
                                entry_price=st.entry_price,
                                exit_price=exit_price,
                                qty=qty,
                                strength=st.strength,
                                exit_reason=exit_reason,
                                gross_pnl=gross_pnl,
                                slippage=slippage,
                            ))
                            st.open = False

                    # --- Entry check ---
                    if not st.open and not is_last_bar:
                        signal = strategy.on_bars(bars_by_symbol, open_position=None)
                        if signal is None:
                            continue

                        entry_price = float(bar.close)
                        override_pct = signal.metadata.get("position_pct")
                        if override_pct is not None:
                            effective_pct = override_pct
                        else:
                            effective_pct = position_pct * max(signal.strength, 0.5)
                        trade_cash = cash * effective_pct
                        raw_qty = trade_cash / entry_price
                        if signal.direction == "short":
                            qty = max(int(raw_qty), 1)
                        else:
                            qty = max(round(raw_qty, 2), 0.01)

                        if signal.direction == "long":
                            cash -= entry_price * qty

                        st.open = True
                        st.direction = signal.direction
                        st.entry_price = entry_price
                        st.qty = qty
                        st.strength = signal.strength
                        st.stop_loss = float(signal.stop_loss)
                        st.take_profit = float(signal.take_profit)
                        st.entry_time = bar.timestamp
                        st.trade_id = str(bar.timestamp.timestamp())

    return trades


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def print_results(trades: list[BacktestTrade], days: int, position_pct: float, symbols: list[str] = None) -> None:
    if not trades:
        print("No trades executed.")
        return

    if symbols is None:
        symbols = ["SPY"]

    strategy_names = ["gap_fill", "orb", "momentum", "midday_reversal", "vwap_reversion", "vwap_trend", "pm_momentum", "oversold_bounce"]

    sym_str = ",".join(symbols)
    print(f"{'=' * 72}")
    print(f"  BACKTEST RESULTS — {days} days — {sym_str} 1-min — pos={position_pct:.0%}")
    print(f"{'=' * 72}\n")

    total_net = 0.0

    # Per-symbol breakdown
    for symbol in symbols:
        sym_trades = [t for t in trades if t.symbol == symbol]
        if not sym_trades:
            continue

        sym_net = sum(t.net_pnl for t in sym_trades)
        sym_wins = len([t for t in sym_trades if t.net_pnl > 0])
        sym_wr = sym_wins / len(sym_trades) * 100 if sym_trades else 0

        print(f"  ── {symbol} ({len(sym_trades)} trades, {sym_wr:.0f}% win rate, ${sym_net:+,.2f}) ──\n")

        for strat in strategy_names:
            strat_trades = [t for t in sym_trades if t.strategy == strat]
            if not strat_trades:
                continue

            wins = [t for t in strat_trades if t.net_pnl > 0]
            losses = [t for t in strat_trades if t.net_pnl <= 0]
            net_pnl = sum(t.net_pnl for t in strat_trades)
            avg_win = sum(t.net_pnl for t in wins) / len(wins) if wins else 0
            avg_loss = sum(t.net_pnl for t in losses) / len(losses) if losses else 0
            win_rate = len(wins) / len(strat_trades) * 100
            total_net += net_pnl

            reasons: dict[str, int] = {}
            for t in strat_trades:
                reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
            reason_str = "  ".join(f"{r}={n}" for r, n in sorted(reasons.items()))

            print(f"    {strat}")
            print(f"      Trades  : {len(strat_trades)}  ({len(wins)}W / {len(losses)}L)  win_rate={win_rate:.0f}%")
            print(f"      Net P&L : ${net_pnl:+.2f}  avg_win=${avg_win:+.2f}  avg_loss=${avg_loss:+.2f}")
            print(f"      Exits   : {reason_str}")
            print()

    # Equity curve for drawdown
    equity = STARTING_CASH
    peak = STARTING_CASH
    max_dd = 0.0
    for t in sorted(trades, key=lambda t: t.exit_time):
        equity += t.net_pnl
        peak = max(peak, equity)
        dd = (peak - equity) / peak * 100
        max_dd = max(max_dd, dd)

    print(f"{'─' * 72}")
    print(f"  Total net P&L : ${total_net:+.2f}  ({len(trades)} trades)")
    print(f"  Final cash    : ${STARTING_CASH + total_net:,.2f}")
    print(f"  Return        : {total_net / STARTING_CASH * 100:+.2f}%")
    print(f"  Max drawdown  : -{max_dd:.2f}%")
    print(f"{'=' * 72}\n")

    print("  Trade log:")
    print(f"  {'date':10s}  {'sym':5s}  {'strat':18s}  {'dir':5s}  {'str':4s}  {'entry':>8s}  {'exit':>8s}  {'qty':>8s}  {'net_pnl':>9s}  reason")
    print(f"  {'-' * 103}")
    for t in sorted(trades, key=lambda t: t.entry_time):
        et_entry = t.entry_time.astimezone(ET)
        print(
            f"  {et_entry.strftime('%Y-%m-%d'):10s}  "
            f"{t.symbol:5s}  {t.strategy:18s}  {t.direction:5s}  "
            f"{t.strength:.2f}  "
            f"{t.entry_price:8.4f}  {t.exit_price:8.4f}  "
            f"{t.qty:8.2f}  {t.net_pnl:>+9.2f}  {t.exit_reason}"
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest intraday strategies")
    parser.add_argument("--days", type=int, default=60, help="Calendar days to backtest")
    parser.add_argument("--pos", type=float, default=1.15, help="Max position size as fraction of cash; strength scales 50–100%% of this (default 1.15)")
    parser.add_argument("--symbols", type=str, default="SPY", help="Comma-separated symbols (default: SPY)")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING)

    symbols = [s.strip().upper() for s in args.symbols.split(",")]

    bars = fetch_bars(args.days, symbols)
    if not bars:
        print("No bars returned. Check your Alpaca credentials.")
        sys.exit(1)

    trades = run_backtest(bars, args.pos, symbols)
    print_results(trades, args.days, args.pos, symbols)
