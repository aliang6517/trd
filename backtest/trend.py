"""
Trend-following backtest — daily SPY bars over 1 year.

Implements five strategies recommended for trend-following:
  1. MA Crossover + ADX filter
  2. MACD with zero-line filter
  3. Donchian Channel Breakout
  4. Dual Momentum (SPY vs AGG rotation)
  5. Time-Series Momentum (TSMOM) with volatility scaling

All strategies use ATR-based position sizing (1% account risk per trade).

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

from config import config

ET = pytz.timezone("America/New_York")
STARTING_CASH = 100_000.0


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_daily_bars(symbols: list[str], days: int) -> dict[str, pd.DataFrame]:
    """Fetch daily OHLCV bars from Alpaca for multiple symbols."""
    client = StockHistoricalDataClient(
        api_key=config.ALPACA_API_KEY,
        secret_key=config.ALPACA_API_SECRET,
    )
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    result = {}
    for symbol in symbols:
        print(f"Fetching {symbol} daily bars from {start.date()} to {end.date()} ...")
        request = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            feed=DataFeed.IEX,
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
# Backtest trade record
# ---------------------------------------------------------------------------

@dataclass
class TrendTrade:
    strategy: str
    direction: str
    symbol: str
    entry_date: datetime
    exit_date: datetime
    entry_price: float
    exit_price: float
    qty: int
    stop_loss: float
    exit_reason: str
    gross_pnl: float
    slippage: float

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.slippage


SLIPPAGE_PER_SHARE = 0.02  # $0.02/share round-trip for daily holds


# ---------------------------------------------------------------------------
# Strategy 1: MA Crossover + ADX filter
# ---------------------------------------------------------------------------

def run_ma_crossover_adx(
    df: pd.DataFrame, risk_pct: float
) -> list[TrendTrade]:
    """
    50/200 SMA crossover, only enter when ADX > 25.
    ATR trailing stop at 2×ATR. Exit when fast MA crosses below slow MA.
    """
    FAST, SLOW, ADX_THRESH = 50, 200, 25
    ATR_MULT = 2.0

    df = df.copy()
    df["sma_fast"] = compute_sma(df["close"], FAST)
    df["sma_slow"] = compute_sma(df["close"], SLOW)
    df["atr"] = compute_atr(df, 14)
    adx_df = compute_adx(df, 14)
    df["adx"] = adx_df["adx"]

    trades: list[TrendTrade] = []
    equity = STARTING_CASH
    in_trade = False
    entry_price = 0.0
    qty = 0
    stop = 0.0
    highest_since_entry = 0.0
    entry_date = None

    warmup = SLOW + 14  # need 200 SMA + ADX warmup

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        close = row["close"]
        atr = row["atr"]

        if in_trade:
            # Update trailing stop
            highest_since_entry = max(highest_since_entry, close)
            trailing_stop = highest_since_entry - ATR_MULT * atr
            stop = max(stop, trailing_stop)

            exit_reason = None
            # Exit: MA crossover reversal
            if row["sma_fast"] < row["sma_slow"]:
                exit_reason = "ma_cross_exit"
            # Exit: trailing stop
            elif close <= stop:
                exit_reason = "trailing_stop"

            if exit_reason:
                gross_pnl = (close - entry_price) * qty
                slippage = SLIPPAGE_PER_SHARE * qty
                equity += gross_pnl - slippage
                trades.append(TrendTrade(
                    strategy="ma_crossover_adx",
                    direction="long",
                    symbol="SPY",
                    entry_date=entry_date,
                    exit_date=row["date"],
                    entry_price=entry_price,
                    exit_price=close,
                    qty=qty,
                    stop_loss=stop,
                    exit_reason=exit_reason,
                    gross_pnl=gross_pnl,
                    slippage=slippage,
                ))
                in_trade = False
        else:
            # Entry: fast > slow, ADX > threshold
            if (row["sma_fast"] > row["sma_slow"]
                    and row["adx"] > ADX_THRESH
                    and atr > 0):
                # Check for fresh crossover (wasn't above yesterday)
                prev = df.iloc[i - 1]
                if prev["sma_fast"] <= prev["sma_slow"] or not trades:
                    qty = atr_position_size(equity, atr, risk_pct, ATR_MULT, close)
                    if qty > 0:
                        entry_price = close
                        stop = close - ATR_MULT * atr
                        highest_since_entry = close
                        entry_date = row["date"]
                        in_trade = True

    # Force close any open position
    if in_trade:
        last = df.iloc[-1]
        gross_pnl = (last["close"] - entry_price) * qty
        slippage = SLIPPAGE_PER_SHARE * qty
        equity += gross_pnl - slippage
        trades.append(TrendTrade(
            strategy="ma_crossover_adx", direction="long", symbol="SPY",
            entry_date=entry_date, exit_date=last["date"],
            entry_price=entry_price, exit_price=last["close"],
            qty=qty, stop_loss=stop, exit_reason="backtest_end",
            gross_pnl=gross_pnl, slippage=slippage,
        ))

    return trades


# ---------------------------------------------------------------------------
# Strategy 2: MACD with zero-line filter
# ---------------------------------------------------------------------------

def run_macd_zero_line(
    df: pd.DataFrame, risk_pct: float
) -> list[TrendTrade]:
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

    trades: list[TrendTrade] = []
    equity = STARTING_CASH
    in_trade = False
    entry_price = 0.0
    qty = 0
    stop = 0.0
    highest_since_entry = 0.0
    entry_date = None

    warmup = 40  # enough for MACD + ATR

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        close = row["close"]
        atr = row["atr"]

        if in_trade:
            highest_since_entry = max(highest_since_entry, close)
            trailing_stop = highest_since_entry - ATR_MULT * atr
            stop = max(stop, trailing_stop)

            exit_reason = None
            # MACD crosses below signal line
            if row["macd"] < row["macd_signal"] and prev["macd"] >= prev["macd_signal"]:
                exit_reason = "macd_cross_exit"
            elif close <= stop:
                exit_reason = "trailing_stop"

            if exit_reason:
                gross_pnl = (close - entry_price) * qty
                slippage = SLIPPAGE_PER_SHARE * qty
                equity += gross_pnl - slippage
                trades.append(TrendTrade(
                    strategy="macd_zero_line",
                    direction="long",
                    symbol="SPY",
                    entry_date=entry_date,
                    exit_date=row["date"],
                    entry_price=entry_price,
                    exit_price=close,
                    qty=qty,
                    stop_loss=stop,
                    exit_reason=exit_reason,
                    gross_pnl=gross_pnl,
                    slippage=slippage,
                ))
                in_trade = False
        else:
            # Entry: MACD crosses above signal AND MACD > 0 (zero-line filter)
            if (row["macd"] > row["macd_signal"]
                    and prev["macd"] <= prev["macd_signal"]
                    and row["macd"] > 0
                    and atr > 0):
                qty = atr_position_size(equity, atr, risk_pct, ATR_MULT, close)
                if qty > 0:
                    entry_price = close
                    stop = close - ATR_MULT * atr
                    highest_since_entry = close
                    entry_date = row["date"]
                    in_trade = True

    if in_trade:
        last = df.iloc[-1]
        gross_pnl = (last["close"] - entry_price) * qty
        slippage = SLIPPAGE_PER_SHARE * qty
        equity += gross_pnl - slippage
        trades.append(TrendTrade(
            strategy="macd_zero_line", direction="long", symbol="SPY",
            entry_date=entry_date, exit_date=last["date"],
            entry_price=entry_price, exit_price=last["close"],
            qty=qty, stop_loss=stop, exit_reason="backtest_end",
            gross_pnl=gross_pnl, slippage=slippage,
        ))

    return trades


# ---------------------------------------------------------------------------
# Strategy 3: Donchian Channel Breakout
# ---------------------------------------------------------------------------

def run_donchian_breakout(
    df: pd.DataFrame, risk_pct: float
) -> list[TrendTrade]:
    """
    20-day Donchian channel breakout entry, 10-day channel exit.
    ATR-based position sizing.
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

    trades: list[TrendTrade] = []
    equity = STARTING_CASH
    in_trade = False
    entry_price = 0.0
    qty = 0
    stop = 0.0
    entry_date = None

    warmup = ENTRY_PERIOD + 5

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        close = row["close"]
        atr = row["atr"]

        if in_trade:
            exit_reason = None
            # Exit: close below 10-day exit channel
            if close < row["exit_lower"]:
                exit_reason = "channel_exit"
            # Backup: ATR stop
            elif close <= stop:
                exit_reason = "atr_stop"

            if exit_reason:
                gross_pnl = (close - entry_price) * qty
                slippage = SLIPPAGE_PER_SHARE * qty
                equity += gross_pnl - slippage
                trades.append(TrendTrade(
                    strategy="donchian_breakout",
                    direction="long",
                    symbol="SPY",
                    entry_date=entry_date,
                    exit_date=row["date"],
                    entry_price=entry_price,
                    exit_price=close,
                    qty=qty,
                    stop_loss=stop,
                    exit_reason=exit_reason,
                    gross_pnl=gross_pnl,
                    slippage=slippage,
                ))
                in_trade = False
        else:
            # Entry: close breaks above 20-day high
            if (pd.notna(row["entry_upper"])
                    and close > row["entry_upper"]
                    and atr > 0):
                qty = atr_position_size(equity, atr, risk_pct, ATR_MULT, close)
                if qty > 0:
                    entry_price = close
                    stop = close - ATR_MULT * atr
                    entry_date = row["date"]
                    in_trade = True

    if in_trade:
        last = df.iloc[-1]
        gross_pnl = (last["close"] - entry_price) * qty
        slippage = SLIPPAGE_PER_SHARE * qty
        equity += gross_pnl - slippage
        trades.append(TrendTrade(
            strategy="donchian_breakout", direction="long", symbol="SPY",
            entry_date=entry_date, exit_date=last["date"],
            entry_price=entry_price, exit_price=last["close"],
            qty=qty, stop_loss=stop, exit_reason="backtest_end",
            gross_pnl=gross_pnl, slippage=slippage,
        ))

    return trades


# ---------------------------------------------------------------------------
# Strategy 4: Dual Momentum (SPY vs AGG rotation)
# ---------------------------------------------------------------------------

def run_dual_momentum(
    data: dict[str, pd.DataFrame], risk_pct: float
) -> list[TrendTrade]:
    """
    Gary Antonacci's Dual Momentum:
    - Compare 12-month returns of SPY vs AGG
    - Absolute filter: only invest if winner's return > 0
    - Rebalance monthly
    - ATR sizing on the chosen instrument
    """
    LOOKBACK = 252  # ~12 months of trading days
    REBAL_FREQ = 21  # ~monthly

    spy = data["SPY"].copy()
    agg = data.get("AGG")
    if agg is None or len(agg) < LOOKBACK + 50:
        print("  [dual_momentum] Insufficient AGG data — skipping.")
        return []

    spy["atr"] = compute_atr(spy, 14)

    # Align on dates
    spy = spy.set_index("date")
    agg = agg.set_index("date")
    common = spy.index.intersection(agg.index).sort_values()

    trades: list[TrendTrade] = []
    equity = STARTING_CASH
    in_trade = False
    holding = ""  # "SPY" or "AGG" or ""
    entry_price = 0.0
    qty = 0
    entry_date = None
    bars_since_rebal = 0

    for idx in range(LOOKBACK, len(common)):
        today = common[idx]
        spy_close = spy.loc[today, "close"]
        agg_close = agg.loc[today, "close"]

        lookback_date = common[idx - LOOKBACK]
        spy_ret = (spy_close / spy.loc[lookback_date, "close"]) - 1
        agg_ret = (agg_close / agg.loc[lookback_date, "close"]) - 1

        bars_since_rebal += 1
        if bars_since_rebal < REBAL_FREQ and in_trade:
            continue

        bars_since_rebal = 0

        # Determine allocation
        if spy_ret > agg_ret and spy_ret > 0:
            new_holding = "SPY"
        elif agg_ret > 0:
            new_holding = "AGG"
        else:
            new_holding = ""  # cash

        # Close existing if different
        if in_trade and new_holding != holding:
            exit_price = spy_close if holding == "SPY" else agg_close
            gross_pnl = (exit_price - entry_price) * qty
            slippage = SLIPPAGE_PER_SHARE * qty
            equity += gross_pnl - slippage
            trades.append(TrendTrade(
                strategy="dual_momentum",
                direction="long",
                symbol=holding,
                entry_date=entry_date,
                exit_date=today,
                entry_price=entry_price,
                exit_price=exit_price,
                qty=qty,
                stop_loss=0,
                exit_reason="rotation",
                gross_pnl=gross_pnl,
                slippage=slippage,
            ))
            in_trade = False

        # Open new position
        if not in_trade and new_holding:
            price = spy_close if new_holding == "SPY" else agg_close
            atr_val = spy.loc[today, "atr"] if new_holding == "SPY" else 0.5  # rough AGG ATR
            qty = atr_position_size(equity, atr_val, risk_pct * 3, 2.0, price)
            # Dual momentum uses larger sizing since it's a slow rotator
            qty = max(qty, int(equity * 0.9 / price))  # ~90% invested
            if qty > 0:
                entry_price = price
                entry_date = today
                holding = new_holding
                in_trade = True

    if in_trade:
        last_date = common[-1]
        exit_price = spy.loc[last_date, "close"] if holding == "SPY" else agg.loc[last_date, "close"]
        gross_pnl = (exit_price - entry_price) * qty
        slippage = SLIPPAGE_PER_SHARE * qty
        equity += gross_pnl - slippage
        trades.append(TrendTrade(
            strategy="dual_momentum", direction="long", symbol=holding,
            entry_date=entry_date, exit_date=last_date,
            entry_price=entry_price, exit_price=exit_price,
            qty=qty, stop_loss=0, exit_reason="backtest_end",
            gross_pnl=gross_pnl, slippage=slippage,
        ))

    return trades


# ---------------------------------------------------------------------------
# Strategy 5: TSMOM with volatility scaling
# ---------------------------------------------------------------------------

def run_tsmom(
    df: pd.DataFrame, risk_pct: float
) -> list[TrendTrade]:
    """
    Time-Series Momentum (Moskowitz, Ooi, Pedersen 2012):
    - Signal: sign of 12-month excess return
    - Position size: target_vol / realized_vol (volatility scaling)
    - Rebalance monthly
    """
    LOOKBACK = 252
    VOL_WINDOW = 60
    TARGET_VOL = 0.10  # 10% annualized target
    REBAL_FREQ = 21

    df = df.copy()
    df["returns"] = df["close"].pct_change()
    df["realized_vol"] = df["returns"].rolling(VOL_WINDOW).std() * np.sqrt(252)
    df["atr"] = compute_atr(df, 14)

    trades: list[TrendTrade] = []
    equity = STARTING_CASH
    in_trade = False
    direction = ""
    entry_price = 0.0
    qty = 0
    entry_date = None
    bars_since_rebal = 0

    warmup = max(LOOKBACK, VOL_WINDOW) + 5

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        close = row["close"]
        bars_since_rebal += 1

        if bars_since_rebal < REBAL_FREQ and in_trade:
            # Check for emergency stop (3× ATR adverse move)
            if row["atr"] > 0:
                adverse = (entry_price - close) if direction == "long" else (close - entry_price)
                if adverse > 3 * row["atr"]:
                    # Emergency exit
                    gross_pnl = -adverse * qty
                    slippage = SLIPPAGE_PER_SHARE * qty
                    equity += gross_pnl - slippage
                    trades.append(TrendTrade(
                        strategy="tsmom", direction=direction, symbol="SPY",
                        entry_date=entry_date, exit_date=row["date"],
                        entry_price=entry_price, exit_price=close,
                        qty=qty, stop_loss=0, exit_reason="emergency_stop",
                        gross_pnl=gross_pnl, slippage=slippage,
                    ))
                    in_trade = False
            continue

        bars_since_rebal = 0

        # 12-month return
        past_close = df.iloc[i - LOOKBACK]["close"]
        mom_return = (close / past_close) - 1
        realized_vol = row["realized_vol"]

        # Target direction
        new_dir = "long" if mom_return > 0 else "short"

        # Close if direction changed or going to cash
        if in_trade and new_dir != direction:
            if direction == "long":
                gross_pnl = (close - entry_price) * qty
            else:
                gross_pnl = (entry_price - close) * qty
            slippage = SLIPPAGE_PER_SHARE * qty
            equity += gross_pnl - slippage
            trades.append(TrendTrade(
                strategy="tsmom", direction=direction, symbol="SPY",
                entry_date=entry_date, exit_date=row["date"],
                entry_price=entry_price, exit_price=close,
                qty=qty, stop_loss=0, exit_reason="signal_flip",
                gross_pnl=gross_pnl, slippage=slippage,
            ))
            in_trade = False

        # Open or maintain position
        if not in_trade and realized_vol > 0:
            # Volatility-scaled position
            vol_scale = min(TARGET_VOL / realized_vol, 2.0)  # cap leverage at 2x
            target_exposure = equity * vol_scale
            qty = max(int(target_exposure / close), 1)
            entry_price = close
            direction = new_dir
            entry_date = row["date"]
            in_trade = True

    if in_trade:
        last = df.iloc[-1]
        close = last["close"]
        if direction == "long":
            gross_pnl = (close - entry_price) * qty
        else:
            gross_pnl = (entry_price - close) * qty
        slippage = SLIPPAGE_PER_SHARE * qty
        equity += gross_pnl - slippage
        trades.append(TrendTrade(
            strategy="tsmom", direction=direction, symbol="SPY",
            entry_date=entry_date, exit_date=last["date"],
            entry_price=entry_price, exit_price=close,
            qty=qty, stop_loss=0, exit_reason="backtest_end",
            gross_pnl=gross_pnl, slippage=slippage,
        ))

    return trades


# ---------------------------------------------------------------------------
# Strategy 6: Composite Regime (combines all signal types)
# ---------------------------------------------------------------------------

def run_composite_regime(
    df: pd.DataFrame, risk_pct: float
) -> list[TrendTrade]:
    """
    Composite trend score combining MA, MACD, RSI momentum, and Donchian.
    Only trades when ADX > 25 (trending regime).
    Score ranges from -4 to +4; trades when |score| >= 2.
    ATR trailing stop for exits.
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

    trades: list[TrendTrade] = []
    equity = STARTING_CASH
    in_trade = False
    direction = ""
    entry_price = 0.0
    qty = 0
    stop = 0.0
    highest_since_entry = 0.0
    lowest_since_entry = 0.0
    entry_date = None

    warmup = 215

    for i in range(warmup, len(df)):
        row = df.iloc[i]
        close = row["close"]
        atr = row["atr"]

        if in_trade:
            if direction == "long":
                highest_since_entry = max(highest_since_entry, close)
                trailing_stop = highest_since_entry - ATR_MULT * atr
                stop = max(stop, trailing_stop)
            else:
                lowest_since_entry = min(lowest_since_entry, close)
                trailing_stop = lowest_since_entry + ATR_MULT * atr
                stop = min(stop, trailing_stop)

            exit_reason = None
            if direction == "long" and close <= stop:
                exit_reason = "trailing_stop"
            elif direction == "short" and close >= stop:
                exit_reason = "trailing_stop"
            # ADX dropping below 20 = regime change
            elif row["adx"] < 20:
                exit_reason = "regime_exit"

            if exit_reason:
                if direction == "long":
                    gross_pnl = (close - entry_price) * qty
                else:
                    gross_pnl = (entry_price - close) * qty
                slippage = SLIPPAGE_PER_SHARE * qty
                equity += gross_pnl - slippage
                trades.append(TrendTrade(
                    strategy="composite_regime",
                    direction=direction,
                    symbol="SPY",
                    entry_date=entry_date,
                    exit_date=row["date"],
                    entry_price=entry_price,
                    exit_price=close,
                    qty=qty,
                    stop_loss=stop,
                    exit_reason=exit_reason,
                    gross_pnl=gross_pnl,
                    slippage=slippage,
                ))
                in_trade = False
        else:
            if row["adx"] <= 25 or atr <= 0:
                continue

            # Composite score
            score = 0
            # 1. MA crossover
            score += 1 if row["sma_fast"] > row["sma_slow"] else -1
            # 2. MACD above/below signal
            score += 1 if row["macd"] > row["macd_signal"] else -1
            # 3. RSI momentum
            score += 1 if row["rsi"] > 50 else -1
            # 4. Donchian breakout
            if pd.notna(row["don_upper"]) and close > row["don_upper"]:
                score += 1
            elif pd.notna(row["don_lower"]) and close < row["don_lower"]:
                score -= 1

            if abs(score) >= 2:
                direction = "long" if score > 0 else "short"
                qty = atr_position_size(equity, atr, risk_pct, ATR_MULT, close)
                if qty > 0:
                    entry_price = close
                    stop = (close - ATR_MULT * atr) if direction == "long" else (close + ATR_MULT * atr)
                    highest_since_entry = close
                    lowest_since_entry = close
                    entry_date = row["date"]
                    in_trade = True

    if in_trade:
        last = df.iloc[-1]
        close = last["close"]
        if direction == "long":
            gross_pnl = (close - entry_price) * qty
        else:
            gross_pnl = (entry_price - close) * qty
        slippage = SLIPPAGE_PER_SHARE * qty
        equity += gross_pnl - slippage
        trades.append(TrendTrade(
            strategy="composite_regime", direction=direction, symbol="SPY",
            entry_date=entry_date, exit_date=last["date"],
            entry_price=entry_price, exit_price=close,
            qty=qty, stop_loss=stop, exit_reason="backtest_end",
            gross_pnl=gross_pnl, slippage=slippage,
        ))

    return trades


# ---------------------------------------------------------------------------
# Buy & Hold benchmark
# ---------------------------------------------------------------------------

def run_buy_and_hold(df: pd.DataFrame) -> list[TrendTrade]:
    """Simple buy-and-hold benchmark from first tradable day."""
    warmup = 252  # align start with TSMOM
    if len(df) <= warmup:
        return []

    entry = df.iloc[warmup]
    exit_ = df.iloc[-1]
    qty = int(STARTING_CASH / entry["close"])
    gross_pnl = (exit_["close"] - entry["close"]) * qty

    return [TrendTrade(
        strategy="buy_and_hold",
        direction="long",
        symbol="SPY",
        entry_date=entry["date"],
        exit_date=exit_["date"],
        entry_price=entry["close"],
        exit_price=exit_["close"],
        qty=qty,
        stop_loss=0,
        exit_reason="backtest_end",
        gross_pnl=gross_pnl,
        slippage=SLIPPAGE_PER_SHARE * qty,
    )]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def print_results(
    all_trades: dict[str, list[TrendTrade]],
    spy_df: pd.DataFrame,
    days: int,
    risk_pct: float,
) -> None:
    strat_order = [
        "ma_crossover_adx",
        "macd_zero_line",
        "donchian_breakout",
        "dual_momentum",
        "tsmom",
        "composite_regime",
        "buy_and_hold",
    ]

    print(f"\n{'=' * 72}")
    print(f"  TREND-FOLLOWING BACKTEST — {days} calendar days — risk/trade={risk_pct:.1%}")
    print(f"  Starting cash: ${STARTING_CASH:,.0f}")
    print(f"{'=' * 72}\n")

    for strat in strat_order:
        trades = all_trades.get(strat, [])
        if not trades:
            print(f"  {strat:22s}  no trades\n")
            continue

        wins = [t for t in trades if t.net_pnl > 0]
        losses = [t for t in trades if t.net_pnl <= 0]
        net_pnl = sum(t.net_pnl for t in trades)
        avg_win = sum(t.net_pnl for t in wins) / len(wins) if wins else 0
        avg_loss = sum(t.net_pnl for t in losses) / len(losses) if losses else 0
        win_rate = len(wins) / len(trades) * 100

        # Equity curve for drawdown and Sharpe
        equity_curve = [STARTING_CASH]
        for t in sorted(trades, key=lambda t: t.exit_date):
            equity_curve.append(equity_curve[-1] + t.net_pnl)

        peak = STARTING_CASH
        max_dd = 0.0
        for eq in equity_curve:
            peak = max(peak, eq)
            dd = (peak - eq) / peak * 100
            max_dd = max(max_dd, dd)

        final_equity = equity_curve[-1]
        total_return = (final_equity - STARTING_CASH) / STARTING_CASH * 100

        # Approximate Sharpe (assume daily returns from trade P&Ls)
        if len(trades) > 1:
            pnls = [t.net_pnl for t in sorted(trades, key=lambda t: t.exit_date)]
            mean_pnl = np.mean(pnls)
            std_pnl = np.std(pnls)
            # Annualize: assume ~20 trades/year for daily strategies
            trades_per_year = len(trades) / (days / 365)
            sharpe = (mean_pnl / std_pnl * np.sqrt(trades_per_year)) if std_pnl > 0 else 0
        else:
            sharpe = 0

        # Hold time stats
        hold_days = []
        for t in trades:
            if hasattr(t.entry_date, 'date'):
                d = (t.exit_date - t.entry_date).days
            else:
                d = 0
            hold_days.append(max(d, 0))
        avg_hold = np.mean(hold_days) if hold_days else 0

        # Profit factor
        gross_wins = sum(t.net_pnl for t in wins) if wins else 0
        gross_losses = abs(sum(t.net_pnl for t in losses)) if losses else 0
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")

        # Exit reasons
        reasons: dict[str, int] = {}
        for t in trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        reason_str = "  ".join(f"{r}={n}" for r, n in sorted(reasons.items()))

        print(f"  {strat}")
        print(f"    Trades       : {len(trades)}  ({len(wins)}W / {len(losses)}L)  win_rate={win_rate:.0f}%")
        print(f"    Net P&L      : ${net_pnl:+,.2f}  return={total_return:+.2f}%")
        print(f"    Avg win/loss : ${avg_win:+,.2f} / ${avg_loss:+,.2f}  profit_factor={profit_factor:.2f}")
        print(f"    Max drawdown : -{max_dd:.2f}%")
        print(f"    Sharpe (ann) : {sharpe:.2f}")
        print(f"    Avg hold     : {avg_hold:.0f} days")
        print(f"    Exits        : {reason_str}")
        print()

    print(f"{'─' * 72}")

    # Trade log
    all_flat = []
    for trades in all_trades.values():
        all_flat.extend(trades)
    all_flat.sort(key=lambda t: t.entry_date)

    print(f"\n  Trade log ({len(all_flat)} trades):")
    print(f"  {'entry':12s}  {'exit':12s}  {'strategy':22s}  {'dir':5s}  {'sym':4s}  {'entry$':>8s}  {'exit$':>8s}  {'qty':>5s}  {'net_pnl':>10s}  reason")
    print(f"  {'-' * 110}")
    for t in all_flat:
        entry_str = t.entry_date.strftime("%Y-%m-%d") if hasattr(t.entry_date, "strftime") else str(t.entry_date)[:10]
        exit_str = t.exit_date.strftime("%Y-%m-%d") if hasattr(t.exit_date, "strftime") else str(t.exit_date)[:10]
        print(
            f"  {entry_str:12s}  {exit_str:12s}  {t.strategy:22s}  {t.direction:5s}  "
            f"{t.symbol:4s}  {t.entry_price:8.2f}  {t.exit_price:8.2f}  "
            f"{t.qty:5d}  {t.net_pnl:>+10.2f}  {t.exit_reason}"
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

    # Fetch data: SPY + AGG (for dual momentum)
    data = fetch_daily_bars(["SPY", "AGG"], args.days)

    spy = data.get("SPY")
    if spy is None or len(spy) < 300:
        print("Insufficient SPY data. Check your Alpaca credentials.")
        sys.exit(1)

    print(f"SPY: {len(spy)} bars, date range: {spy.iloc[0]['date'].date()} → {spy.iloc[-1]['date'].date()}")
    print(f"Running all trend-following strategies ...\n")

    all_trades: dict[str, list[TrendTrade]] = {}

    # Run each strategy
    all_trades["ma_crossover_adx"] = run_ma_crossover_adx(spy, args.risk)
    print(f"  ma_crossover_adx : {len(all_trades['ma_crossover_adx'])} trades")

    all_trades["macd_zero_line"] = run_macd_zero_line(spy, args.risk)
    print(f"  macd_zero_line   : {len(all_trades['macd_zero_line'])} trades")

    all_trades["donchian_breakout"] = run_donchian_breakout(spy, args.risk)
    print(f"  donchian_breakout: {len(all_trades['donchian_breakout'])} trades")

    all_trades["dual_momentum"] = run_dual_momentum(data, args.risk)
    print(f"  dual_momentum    : {len(all_trades['dual_momentum'])} trades")

    all_trades["tsmom"] = run_tsmom(spy, args.risk)
    print(f"  tsmom            : {len(all_trades['tsmom'])} trades")

    all_trades["composite_regime"] = run_composite_regime(spy, args.risk)
    print(f"  composite_regime : {len(all_trades['composite_regime'])} trades")

    all_trades["buy_and_hold"] = run_buy_and_hold(spy)
    print(f"  buy_and_hold     : {len(all_trades['buy_and_hold'])} trades (benchmark)")

    print_results(all_trades, spy, args.days, args.risk)
