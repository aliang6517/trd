"""
Trend-following backtest — daily SPY bars over 1 year.

Implements five strategies recommended for trend-following:
  1. MA Crossover + ADX filter
  2. MACD with zero-line filter
  3. Donchian Channel Breakout
  4. Dual Momentum (SPY vs AGG rotation)
  5. Time-Series Momentum (TSMOM) with volatility scaling

All strategies use ATR-based position sizing (1% account risk per trade).

Fill model (backtest/fills.py): a signal computed from day t's close fills at
day t+1's OPEN (never the same close).  Stops are fixed at the prior close and
checked intrabar with the day's high/low (gap-through fills at the open).
Open positions are closed at the final close ("backtest_end").  Costs: slippage
$0.01/share/side, FINRA TAF, SEC fee, 0.3%/yr short borrow (CostModel).
Sharpe uses a daily mark-to-market equity series incl. flat days, sqrt(252).
Each strategy is compared with buy & hold SPY over ITS OWN active window
(first tradable day -> last day), so the warm-up period is excluded for both.

Usage:
    python -m backtest.trend                   # 1-year backtest, default settings
    python -m backtest.trend --days 730        # 2-year backtest
    python -m backtest.trend --risk 0.02       # 2% risk per trade
"""
import argparse
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pandas as pd
import pytz
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed

from backtest.fills import (COSTS, STARTING_CASH, Trade, build_trade,
                            buy_and_hold_metrics, compute_metrics, metrics_line,
                            resolve_stop_target, to_date)
from config import config

ET = pytz.timezone("America/New_York")


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_daily_bars(symbols: list[str], days: int) -> dict[str, pd.DataFrame]:
    """Fetch daily OHLCV bars from Alpaca for multiple symbols."""
    client = StockHistoricalDataClient(
        api_key=config.ALPACA_API_KEY,
        secret_key=config.ALPACA_API_SECRET,
    )
    end = datetime.now(timezone.utc) - timedelta(minutes=20)  # free SIP excludes last 15 min
    start = end - timedelta(days=days)

    result = {}
    for symbol in symbols:
        print(f"Fetching {symbol} daily bars from {start.date()} to {end.date()} ...")
        request = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            feed=DataFeed.SIP,
        )
        bar_set = client.get_stock_bars(request)
        raw_bars = bar_set[symbol]

        rows = []
        for b in raw_bars:
            ts = b.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            rows.append({
                "date": ts,
                "open": float(b.open),
                "high": float(b.high),
                "low": float(b.low),
                "close": float(b.close),
                "volume": int(b.volume),
            })

        df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        print(f"  {symbol}: {len(df)} daily bars loaded.")
        result[symbol] = df

    print()
    return result


# ---------------------------------------------------------------------------
# Technical indicators (all computed on pandas DataFrames)
# ---------------------------------------------------------------------------

def compute_sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Compute ADX, +DI, -DI using Wilder's smoothing."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    # True Range
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # Directional Movement
    up_move = high - prev_high
    down_move = prev_low - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    # Wilder's smoothing (equivalent to EMA with alpha = 1/period)
    alpha = 1.0 / period
    atr_smooth = pd.Series(tr, index=df.index).ewm(alpha=alpha, adjust=False).mean()
    plus_dm_smooth = pd.Series(plus_dm, index=df.index, dtype=float).ewm(alpha=alpha, adjust=False).mean()
    minus_dm_smooth = pd.Series(minus_dm, index=df.index, dtype=float).ewm(alpha=alpha, adjust=False).mean()

    plus_di = 100 * plus_dm_smooth / atr_smooth
    minus_di = 100 * minus_dm_smooth / atr_smooth

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    dx = dx.replace([np.inf, -np.inf], 0).fillna(0)
    adx = dx.ewm(alpha=alpha, adjust=False).mean()

    return pd.DataFrame({
        "adx": adx,
        "plus_di": plus_di,
        "minus_di": minus_di,
    }, index=df.index)


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD line, signal line, histogram."""
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_donchian(df: pd.DataFrame, entry_period: int = 20, exit_period: int = 10):
    """Donchian channel upper/lower for entry and exit."""
    entry_upper = df["high"].rolling(entry_period).max()
    entry_lower = df["low"].rolling(entry_period).min()
    exit_upper = df["high"].rolling(exit_period).max()
    exit_lower = df["low"].rolling(exit_period).min()
    return entry_upper, entry_lower, exit_upper, exit_lower


# ---------------------------------------------------------------------------
# ATR-based position sizing
# ---------------------------------------------------------------------------

def atr_position_size(
    equity: float,
    atr: float,
    risk_pct: float = 0.01,
    atr_multiplier: float = 2.0,
    price: float = 1.0,
) -> int:
    """Compute position size risking risk_pct of equity with ATR-based stop."""
    if atr <= 0 or price <= 0:
        return 0
    stop_distance = atr_multiplier * atr
    risk_amount = equity * risk_pct
    shares = int(risk_amount / stop_distance)
    # Cap at 100% of equity
    max_shares = int(equity / price)
    return max(min(shares, max_shares), 0)


# ---------------------------------------------------------------------------
# Daily position book (single position, fills supplied by the caller)
# ---------------------------------------------------------------------------

@dataclass
class TrendRun:
    trades: list[Trade]
    start_date: object          # first day the strategy could trade (post warm-up)


class DailyBook:
    """Tracks one open position and realised equity for a daily-bar strategy."""

    def __init__(self, strategy: str):
        self.strategy = strategy
        self.trades: list[Trade] = []
        self.equity = STARTING_CASH
        self.pos: dict | None = None

    @property
    def in_trade(self) -> bool:
        return self.pos is not None

    def open(self, direction: str, symbol: str, date, ref: float, qty: float,
             stop: float = 0.0) -> None:
        self.pos = dict(direction=direction, symbol=symbol, date=date, ref=ref,
                        qty=qty, stop=stop)

    def close(self, date, ref: float, reason: str) -> None:
        p = self.pos
        t = build_trade(self.strategy, p["direction"], p["symbol"], p["date"], date,
                        p["ref"], ref, p["qty"], reason)
        self.trades.append(t)
        self.equity += t.net_pnl
        self.pos = None

    def check_stop(self, row, reason: str) -> bool:
        """Intrabar stop test with today's O/H/L; closes the position if hit."""
        p = self.pos
        if not p or p["stop"] <= 0:
            return False
        hit = resolve_stop_target(p["direction"], row["open"], row["high"], row["low"],
                                  p["stop"], None)
        if hit:
            self.close(row["date"], hit[1], reason)
            return True
        return False


# ---------------------------------------------------------------------------
# Strategy 1: MA Crossover + ADX filter
# ---------------------------------------------------------------------------

def run_ma_crossover_adx(df: pd.DataFrame, risk_pct: float) -> TrendRun:
    """
    50/200 SMA crossover, only enter when ADX > 25.
    ATR trailing stop at 2xATR. Exit when fast MA crosses below slow MA.
    Signals use day t's close and fill at day t+1's open.
    """
    FAST, SLOW, ADX_THRESH = 50, 200, 25
    ATR_MULT = 2.0

    df = df.copy()
    df["sma_fast"] = compute_sma(df["close"], FAST)
    df["sma_slow"] = compute_sma(df["close"], SLOW)
    df["atr"] = compute_atr(df, 14)
    adx_df = compute_adx(df, 14)
    df["adx"] = adx_df["adx"]

    book = DailyBook("ma_crossover_adx")
    stop = highest = 0.0
    pend_entry = None       # (qty, stop)
    pend_exit = None
    warmup = SLOW + 14

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        close, atr = row["close"], row["atr"]
        acted = False

        # 1) yesterday's decisions fill at today's open
        if book.in_trade and pend_exit:
            book.close(row["date"], row["open"], pend_exit)
            acted = True
        pend_exit = None
        if not book.in_trade and pend_entry:
            qty, stop = pend_entry
            book.open("long", "SPY", row["date"], row["open"], qty, stop)
            highest = df.iloc[i - 1]["close"]
        pend_entry = None

        # 2) intrabar stop (level fixed at the prior close)
        if book.in_trade and book.check_stop(row, "trailing_stop"):
            acted = True

        # 3) end-of-day decisions
        if book.in_trade:
            highest = max(highest, close)
            stop = max(stop, highest - ATR_MULT * atr)
            book.pos["stop"] = stop
            if row["sma_fast"] < row["sma_slow"]:
                pend_exit = "ma_cross_exit"
        elif not acted:
            if (row["sma_fast"] > row["sma_slow"] and row["adx"] > ADX_THRESH and atr > 0):
                prev = df.iloc[i - 1]
                if prev["sma_fast"] <= prev["sma_slow"] or not book.trades:
                    qty = atr_position_size(book.equity, atr, risk_pct, ATR_MULT, close)
                    if qty > 0:
                        pend_entry = (qty, close - ATR_MULT * atr)

    if book.in_trade:
        last = df.iloc[-1]
        book.close(last["date"], last["close"], "backtest_end")
    return TrendRun(book.trades, df.iloc[warmup]["date"])


# ---------------------------------------------------------------------------
# Strategy 2: MACD with zero-line filter
# ---------------------------------------------------------------------------

def run_macd_zero_line(df: pd.DataFrame, risk_pct: float) -> TrendRun:
    """
    MACD(12,26,9) crossover with zero-line filter.
    Long when MACD crosses above signal AND MACD > 0.
    Exit when MACD crosses below signal, or trailing stop hit.
    """
    ATR_MULT = 2.0

    df = df.copy()
    macd_line, signal_line, histogram = compute_macd(df["close"], 12, 26, 9)
    df["macd"] = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"] = histogram
    df["atr"] = compute_atr(df, 14)

    book = DailyBook("macd_zero_line")
    stop = highest = 0.0
    pend_entry = None
    pend_exit = None
    warmup = 40

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        close, atr = row["close"], row["atr"]
        acted = False

        if book.in_trade and pend_exit:
            book.close(row["date"], row["open"], pend_exit)
            acted = True
        pend_exit = None
        if not book.in_trade and pend_entry:
            qty, stop = pend_entry
            book.open("long", "SPY", row["date"], row["open"], qty, stop)
            highest = prev["close"]
        pend_entry = None

        if book.in_trade and book.check_stop(row, "trailing_stop"):
            acted = True

        if book.in_trade:
            highest = max(highest, close)
            stop = max(stop, highest - ATR_MULT * atr)
            book.pos["stop"] = stop
            if row["macd"] < row["macd_signal"] and prev["macd"] >= prev["macd_signal"]:
                pend_exit = "macd_cross_exit"
        elif not acted:
            if (row["macd"] > row["macd_signal"] and prev["macd"] <= prev["macd_signal"]
                    and row["macd"] > 0 and atr > 0):
                qty = atr_position_size(book.equity, atr, risk_pct, ATR_MULT, close)
                if qty > 0:
                    pend_entry = (qty, close - ATR_MULT * atr)

    if book.in_trade:
        last = df.iloc[-1]
        book.close(last["date"], last["close"], "backtest_end")
    return TrendRun(book.trades, df.iloc[warmup]["date"])


# ---------------------------------------------------------------------------
# Strategy 3: Donchian Channel Breakout
# ---------------------------------------------------------------------------

def run_donchian_breakout(df: pd.DataFrame, risk_pct: float) -> TrendRun:
    """
    20-day Donchian channel breakout entry, 10-day channel exit.
    ATR-based position sizing; fixed 2xATR backup stop.
    """
    ENTRY_PERIOD, EXIT_PERIOD = 20, 10
    ATR_MULT = 2.0

    df = df.copy()
    entry_upper, entry_lower, exit_upper, exit_lower = compute_donchian(
        df, ENTRY_PERIOD, EXIT_PERIOD
    )
    df["entry_upper"] = entry_upper.shift(1)  # use prior day's channel
    df["entry_lower"] = entry_lower.shift(1)
    df["exit_lower"] = exit_lower.shift(1)
    df["atr"] = compute_atr(df, 14)

    book = DailyBook("donchian_breakout")
    pend_entry = None
    pend_exit = None
    warmup = ENTRY_PERIOD + 5

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        close, atr = row["close"], row["atr"]
        acted = False

        if book.in_trade and pend_exit:
            book.close(row["date"], row["open"], pend_exit)
            acted = True
        pend_exit = None
        if not book.in_trade and pend_entry:
            qty, stop = pend_entry
            book.open("long", "SPY", row["date"], row["open"], qty, stop)
        pend_entry = None

        if book.in_trade and book.check_stop(row, "atr_stop"):
            acted = True

        if book.in_trade:
            if close < row["exit_lower"]:
                pend_exit = "channel_exit"
        elif not acted:
            if pd.notna(row["entry_upper"]) and close > row["entry_upper"] and atr > 0:
                qty = atr_position_size(book.equity, atr, risk_pct, ATR_MULT, close)
                if qty > 0:
                    pend_entry = (qty, close - ATR_MULT * atr)

    if book.in_trade:
        last = df.iloc[-1]
        book.close(last["date"], last["close"], "backtest_end")
    return TrendRun(book.trades, df.iloc[warmup]["date"])


# ---------------------------------------------------------------------------
# Strategy 4: Dual Momentum (SPY vs AGG rotation)
# ---------------------------------------------------------------------------

def run_dual_momentum(data: dict[str, pd.DataFrame], risk_pct: float) -> TrendRun:
    """
    Gary Antonacci's Dual Momentum:
    - Compare 12-month returns of SPY vs AGG
    - Absolute filter: only invest if winner's return > 0
    - Rebalance monthly (decision at the close, rotation fills next open)
    - ATR sizing on the chosen instrument
    """
    LOOKBACK = 252  # ~12 months of trading days
    REBAL_FREQ = 21  # ~monthly

    spy = data["SPY"].copy()
    agg = data.get("AGG")
    if agg is None or len(agg) < LOOKBACK + 50:
        print("  [dual_momentum] Insufficient AGG data - skipping.")
        return TrendRun([], None)

    spy["atr"] = compute_atr(spy, 14)

    spy = spy.set_index("date")
    agg = agg.set_index("date")
    common = spy.index.intersection(agg.index).sort_values()
    frames = {"SPY": spy, "AGG": agg}

    book = DailyBook("dual_momentum")
    holding = ""              # instrument currently held (after fills)
    pending = None            # (new_holding, atr_for_sizing) decided yesterday
    bars_since_rebal = 0

    for idx in range(LOOKBACK, len(common)):
        today = common[idx]

        # 1) yesterday's rotation fills at today's open
        if pending is not None:
            new_holding, atr_val = pending
            pending = None
            if book.in_trade and new_holding != holding:
                book.close(today, frames[holding].loc[today, "open"], "rotation")
                holding = ""
            if not book.in_trade and new_holding:
                price = frames[new_holding].loc[today, "open"]
                qty = atr_position_size(book.equity, atr_val, risk_pct * 3, 2.0, price)
                # Dual momentum uses larger sizing since it's a slow rotator
                qty = max(qty, int(book.equity * 0.9 / price))  # ~90% invested
                if qty > 0:
                    book.open("long", new_holding, today, price, qty)
                    holding = new_holding

        # 2) decision at today's close
        spy_close = spy.loc[today, "close"]
        agg_close = agg.loc[today, "close"]
        lookback_date = common[idx - LOOKBACK]
        spy_ret = (spy_close / spy.loc[lookback_date, "close"]) - 1
        agg_ret = (agg_close / agg.loc[lookback_date, "close"]) - 1

        bars_since_rebal += 1
        if bars_since_rebal < REBAL_FREQ and book.in_trade:
            continue
        bars_since_rebal = 0

        if spy_ret > agg_ret and spy_ret > 0:
            new_holding = "SPY"
        elif agg_ret > 0:
            new_holding = "AGG"
        else:
            new_holding = ""  # cash

        if new_holding != holding:
            atr_val = spy.loc[today, "atr"] if new_holding == "SPY" else 0.5  # rough AGG ATR
            pending = (new_holding, atr_val)

    if book.in_trade:
        last_date = common[-1]
        book.close(last_date, frames[holding].loc[last_date, "close"], "backtest_end")
    return TrendRun(book.trades, common[LOOKBACK])


# ---------------------------------------------------------------------------
# Strategy 5: TSMOM with volatility scaling
# ---------------------------------------------------------------------------

def run_tsmom(df: pd.DataFrame, risk_pct: float) -> TrendRun:
    """
    Time-Series Momentum (Moskowitz, Ooi, Pedersen 2012):
    - Signal: sign of 12-month excess return
    - Position size: target_vol / realized_vol (volatility scaling)
    - Rebalance monthly (decision at the close, fills next open)
    - Emergency stop 3xATR from entry (ATR as of the prior close), intrabar
    """
    LOOKBACK = 252
    VOL_WINDOW = 60
    TARGET_VOL = 0.10  # 10% annualized target
    REBAL_FREQ = 21

    df = df.copy()
    df["returns"] = df["close"].pct_change()
    df["realized_vol"] = df["returns"].rolling(VOL_WINDOW).std() * np.sqrt(252)
    df["atr"] = compute_atr(df, 14)

    book = DailyBook("tsmom")
    pend_flip = False          # close current position at next open
    pend_entry = None          # (direction, qty)
    bars_since_rebal = 0
    warmup = max(LOOKBACK, VOL_WINDOW) + 5

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        close = row["close"]
        bars_since_rebal += 1

        # 1) fills at today's open
        if book.in_trade and pend_flip:
            book.close(row["date"], row["open"], "signal_flip")
        pend_flip = False
        if not book.in_trade and pend_entry:
            direction, qty = pend_entry
            book.open(direction, "SPY", row["date"], row["open"], qty)
            atr_prev = df.iloc[i - 1]["atr"]
            if atr_prev > 0:
                book.pos["stop"] = (row["open"] - 3 * atr_prev if direction == "long"
                                    else row["open"] + 3 * atr_prev)
        pend_entry = None

        # 2) intrabar emergency stop; original skipped the rest of that day
        if book.in_trade and book.check_stop(row, "emergency_stop"):
            continue

        # 3) monthly rebalance decision at the close
        if bars_since_rebal < REBAL_FREQ and book.in_trade:
            continue
        bars_since_rebal = 0

        past_close = df.iloc[i - LOOKBACK]["close"]
        mom_return = (close / past_close) - 1
        realized_vol = row["realized_vol"]
        new_dir = "long" if mom_return > 0 else "short"

        if book.in_trade and new_dir != book.pos["direction"]:
            pend_flip = True
        if (not book.in_trade or pend_flip) and realized_vol > 0:
            vol_scale = min(TARGET_VOL / realized_vol, 2.0)  # cap leverage at 2x
            qty = max(int(book.equity * vol_scale / close), 1)
            pend_entry = (new_dir, qty)

    if book.in_trade:
        last = df.iloc[-1]
        book.close(last["date"], last["close"], "backtest_end")
    return TrendRun(book.trades, df.iloc[warmup]["date"])


# ---------------------------------------------------------------------------
# Strategy 6: Composite Regime (combines all signal types)
# ---------------------------------------------------------------------------

def run_composite_regime(df: pd.DataFrame, risk_pct: float) -> TrendRun:
    """
    Composite trend score combining MA, MACD, RSI momentum, and Donchian.
    Only trades when ADX > 25 (trending regime).
    Score ranges from -4 to +4; trades when |score| >= 2.
    ATR trailing stop (intrabar) and ADX<20 regime exit (next open).
    """
    ATR_MULT = 2.5

    df = df.copy()
    df["sma_fast"] = compute_sma(df["close"], 50)
    df["sma_slow"] = compute_sma(df["close"], 200)
    df["atr"] = compute_atr(df, 14)

    adx_df = compute_adx(df, 14)
    df["adx"] = adx_df["adx"]
    df["plus_di"] = adx_df["plus_di"]
    df["minus_di"] = adx_df["minus_di"]

    macd_line, signal_line, _ = compute_macd(df["close"], 12, 26, 9)
    df["macd"] = macd_line
    df["macd_signal"] = signal_line

    entry_upper, entry_lower, _, _ = compute_donchian(df, 20, 10)
    df["don_upper"] = entry_upper.shift(1)
    df["don_lower"] = entry_lower.shift(1)

    # RSI(14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - 100 / (1 + rs)

    book = DailyBook("composite_regime")
    stop = extreme = 0.0
    pend_entry = None       # (direction, qty, stop)
    pend_exit = None
    warmup = 215

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        close, atr = row["close"], row["atr"]
        acted = False

        if book.in_trade and pend_exit:
            book.close(row["date"], row["open"], pend_exit)
            acted = True
        pend_exit = None
        if not book.in_trade and pend_entry:
            direction, qty, stop = pend_entry
            book.open(direction, "SPY", row["date"], row["open"], qty, stop)
            extreme = df.iloc[i - 1]["close"]
        pend_entry = None

        if book.in_trade and book.check_stop(row, "trailing_stop"):
            acted = True

        if book.in_trade:
            if book.pos["direction"] == "long":
                extreme = max(extreme, close)
                stop = max(stop, extreme - ATR_MULT * atr)
            else:
                extreme = min(extreme, close)
                stop = min(stop, extreme + ATR_MULT * atr)
            book.pos["stop"] = stop
            if row["adx"] < 20:   # regime change
                pend_exit = "regime_exit"
        elif not acted:
            if row["adx"] <= 25 or atr <= 0:
                continue

            score = 0
            score += 1 if row["sma_fast"] > row["sma_slow"] else -1
            score += 1 if row["macd"] > row["macd_signal"] else -1
            score += 1 if row["rsi"] > 50 else -1
            if pd.notna(row["don_upper"]) and close > row["don_upper"]:
                score += 1
            elif pd.notna(row["don_lower"]) and close < row["don_lower"]:
                score -= 1

            if abs(score) >= 2:
                direction = "long" if score > 0 else "short"
                qty = atr_position_size(book.equity, atr, risk_pct, ATR_MULT, close)
                if qty > 0:
                    st = (close - ATR_MULT * atr) if direction == "long" else (close + ATR_MULT * atr)
                    pend_entry = (direction, qty, st)

    if book.in_trade:
        last = df.iloc[-1]
        book.close(last["date"], last["close"], "backtest_end")
    return TrendRun(book.trades, df.iloc[warmup]["date"])


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def print_results(
    runs: dict[str, TrendRun],
    data: dict[str, pd.DataFrame],
    days: int,
    risk_pct: float,
) -> None:
    spy = data["SPY"]
    dates = [to_date(d) for d in spy["date"]]
    opens = {to_date(r["date"]): float(r["open"]) for _, r in spy.iterrows()}
    closes_by_symbol = {
        sym: {to_date(r["date"]): float(r["close"]) for _, r in df.iterrows()}
        for sym, df in data.items()
    }

    print(f"\n{'=' * 118}")
    print(f"  TREND-FOLLOWING BACKTEST - {days} calendar days - risk/trade={risk_pct:.1%}  "
          f"({dates[0]} -> {dates[-1]})")
    print(f"  Starting cash: ${STARTING_CASH:,.0f}   benchmark: buy & hold SPY over each strategy's own active window")
    print(f"{'=' * 118}\n")

    for strat, run in runs.items():
        if run.start_date is None:
            print(f"  {strat:20s}  skipped\n")
            continue
        lo = dates.index(to_date(run.start_date))
        m = compute_metrics(run.trades, dates, closes_by_symbol, STARTING_CASH, lo, None)
        bench = buy_and_hold_metrics(dates, opens, closes_by_symbol["SPY"], STARTING_CASH, lo, None)
        print(metrics_line(strat, m, bench))
        reasons: dict[str, int] = {}
        for t in run.trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        print(f"  {'':20s} window {dates[lo]} -> {dates[-1]} ({m.n_days} days)  "
              f"buy&hold SPY: ret={bench.return_pct:+.2f}%  Sharpe={bench.sharpe:.2f}  maxDD=-{bench.max_dd_pct:.2f}%")
        print(f"  {'':20s} exits: " + "  ".join(f"{r}={n}" for r, n in sorted(reasons.items())))
        print()

    all_flat = [t for r in runs.values() for t in r.trades]
    all_flat.sort(key=lambda t: t.entry_time)
    print(f"  Trade log ({len(all_flat)} trades):")
    print(f"  {'entry':12s}  {'exit':12s}  {'strategy':20s}  {'dir':5s}  {'sym':4s}  {'entry$':>8s}  {'exit$':>8s}  {'qty':>5s}  {'net_pnl':>10s}  reason")
    print(f"  {'-' * 112}")
    for t in all_flat:
        print(
            f"  {str(to_date(t.entry_time)):12s}  {str(to_date(t.exit_time)):12s}  {t.strategy:20s}  {t.direction:5s}  "
            f"{t.symbol:4s}  {t.entry_price:8.2f}  {t.exit_price:8.2f}  "
            f"{t.qty:5.0f}  {t.net_pnl:>+10.2f}  {t.exit_reason}"
        )
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest trend-following strategies on daily bars")
    parser.add_argument("--days", type=int, default=620,
                        help="Calendar days of data to fetch (default 620 = ~1yr signal + 1yr warmup)")
    parser.add_argument("--risk", type=float, default=0.01,
                        help="Risk per trade as fraction of equity (default 0.01 = 1%%)")
    args = parser.parse_args()

    data = fetch_daily_bars(["SPY", "AGG"], args.days)

    spy = data.get("SPY")
    if spy is None or len(spy) < 300:
        print("Insufficient SPY data. Check your Alpaca credentials.")
        sys.exit(1)

    print(f"SPY: {len(spy)} bars, date range: {spy.iloc[0]['date'].date()} -> {spy.iloc[-1]['date'].date()}")
    print("Running all trend-following strategies ...\n")

    runs: dict[str, TrendRun] = {
        "ma_crossover_adx": run_ma_crossover_adx(spy, args.risk),
        "macd_zero_line": run_macd_zero_line(spy, args.risk),
        "donchian_breakout": run_donchian_breakout(spy, args.risk),
        "dual_momentum": run_dual_momentum(data, args.risk),
        "tsmom": run_tsmom(spy, args.risk),
        "composite_regime": run_composite_regime(spy, args.risk),
    }
    for name, r in runs.items():
        print(f"  {name:18s}: {len(r.trades)} trades")

    print_results(runs, data, args.days, args.risk)
