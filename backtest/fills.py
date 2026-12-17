"""
Shared fill, cost and performance-metric helpers for every backtest in this
package (main, osb, mdr, atf, trend).

Fill conventions (see also backtest/engine.py):
  * A signal produced from bar t's close fills at bar t+1's OPEN (intraday) or
    the next day's open (daily replays).  Never at the same bar's close.
  * Exception: market-on-close (MOC) strategies (OSB decides at 15:50 ET) fill
    at that session's closing price plus an extra MOC slippage penalty
    (CostModel.moc_extra_slippage).
  * Stops/targets are checked intrabar with high/low.  If the bar OPENS through
    the level the fill is at the open (gap-through); otherwise at the level.
    If both stop and target are touched in one bar the stop is assumed first.

Cost model (one place: CostModel / COSTS):
  * half-spread slippage per share per side, applied to EVERY fill
  * commission per share (default $0)
  * FINRA TAF per share sold, capped per trade
  * SEC Section 31 fee as a rate on sell notional
  * short borrow, annual rate prorated by hold time on entry notional

Performance metrics are computed from a DAILY equity series that includes flat
days (zero P&L), Sharpe annualised with sqrt(252), zero risk-free rate.
Multi-day holds are marked to market at each daily close when closes are given.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

import pytz

ET = pytz.timezone("America/New_York")
TRADING_DAYS = 252
SECONDS_PER_YEAR = 365.0 * 24 * 3600
STARTING_CASH = 100_000.0


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CostModel:
    slippage_per_share: float = 0.01        # half-spread, per share per side
    commission_per_share: float = 0.0
    taf_per_share: float = 0.000166         # FINRA TAF, per share SOLD
    taf_cap: float = 8.30                   # per trade (sell leg)
    sec_fee_rate: float = 0.0000278         # per $ of sell notional
    borrow_rate_annual: float = 0.003       # short borrow, 0.3%/yr
    moc_extra_slippage: float = 0.01        # added on top for market-on-close fills


COSTS = CostModel()


def apply_slippage(side: str, ref_price: float, moc: bool = False,
                   model: CostModel = COSTS) -> float:
    """Price actually paid/received: buys fill higher, sells fill lower."""
    slip = slippage_per_share(moc, model)
    return ref_price + slip if side == "buy" else ref_price - slip


def slippage_per_share(moc: bool = False, model: CostModel = COSTS) -> float:
    return model.slippage_per_share + (model.moc_extra_slippage if moc else 0.0)


def sell_leg_fees(qty: float, fill_price: float, model: CostModel = COSTS) -> float:
    """Regulatory fees on the sell leg: TAF (capped) + SEC Section 31."""
    taf = min(qty * model.taf_per_share, model.taf_cap)
    sec = qty * fill_price * model.sec_fee_rate
    return taf + sec


def borrow_cost(qty: float, entry_price: float, hold_seconds: float,
                model: CostModel = COSTS) -> float:
    return qty * entry_price * model.borrow_rate_annual * max(hold_seconds, 0.0) / SECONDS_PER_YEAR


# ---------------------------------------------------------------------------
# Trade record
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    """
    One round trip.  entry_price / exit_price are the REFERENCE prices (open,
    stop level, close ...) before slippage; gross_pnl is computed on them and
    every cost is itemised so net_pnl = gross - slippage - fees - borrow.
    """
    strategy: str
    direction: str
    symbol: str
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    qty: float
    exit_reason: str
    gross_pnl: float
    slippage: float
    fees: float
    borrow: float
    strength: float = 0.0

    @property
    def costs(self) -> float:
        return self.slippage + self.fees + self.borrow

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.costs


def build_trade(strategy: str, direction: str, symbol: str,
                entry_time: datetime, exit_time: datetime,
                entry_ref: float, exit_ref: float, qty: float, reason: str,
                strength: float = 0.0, entry_moc: bool = False,
                exit_moc: bool = False, model: CostModel = COSTS) -> Trade:
    """Price a round trip: gross on reference prices, costs on every leg."""
    long = direction == "long"
    sign = 1.0 if long else -1.0
    gross = sign * (exit_ref - entry_ref) * qty

    e_slip = slippage_per_share(entry_moc, model)
    x_slip = slippage_per_share(exit_moc, model)
    slippage = (e_slip + x_slip) * qty

    # fills with slippage (used for sell-leg notional)
    entry_fill = apply_slippage("buy" if long else "sell", entry_ref, entry_moc, model)
    exit_fill = apply_slippage("sell" if long else "buy", exit_ref, exit_moc, model)

    fees = 2 * qty * model.commission_per_share
    sell_qty, sell_px = (qty, exit_fill) if long else (qty, entry_fill)
    fees += sell_leg_fees(sell_qty, sell_px, model)

    borrow = 0.0
    if not long:
        borrow = borrow_cost(qty, entry_fill, (exit_time - entry_time).total_seconds(), model)

    return Trade(strategy=strategy, direction=direction, symbol=symbol,
                 entry_time=entry_time, exit_time=exit_time,
                 entry_price=entry_ref, exit_price=exit_ref, qty=qty,
                 exit_reason=reason, gross_pnl=gross, slippage=slippage,
                 fees=fees, borrow=borrow, strength=strength)


# ---------------------------------------------------------------------------
# Intrabar stop / target resolution
# ---------------------------------------------------------------------------

def next_open_fill(opens: list[float], signal_idx: int) -> Optional[float]:
    """Fill price for a signal generated on bar `signal_idx`: the NEXT bar's open."""
    j = signal_idx + 1
    return opens[j] if j < len(opens) else None


def resolve_stop_target(direction: str, o: float, h: float, l: float,
                        stop: Optional[float], target: Optional[float]
                        ) -> Optional[tuple[str, float]]:
    """
    Check a stop and/or target against one bar.  Returns (reason, fill_price)
    or None.  Gap-through fills at the open; otherwise at the level.  If both
    are touched the stop wins (conservative).  A level <= 0 / None is ignored.
    """
    has_stop = stop is not None and stop > 0
    has_tgt = target is not None and target > 0

    if direction == "long":
        if has_stop and (o <= stop or l <= stop):
            return "stop_loss", (o if o <= stop else stop)
        if has_tgt and (o >= target or h >= target):
            return "take_profit", (o if o >= target else target)
    else:
        if has_stop and (o >= stop or h >= stop):
            return "stop_loss", (o if o >= stop else stop)
        if has_tgt and (o <= target or l <= target):
            return "take_profit", (o if o <= target else target)
    return None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class Metrics:
    start_equity: float
    final_equity: float
    net_pnl: float
    return_pct: float
    sharpe: float
    max_dd_pct: float
    n_trades: int
    win_rate: float          # percent
    avg_net: float           # avg net-of-cost P&L per trade
    profit_factor: float
    n_days: int


def to_date(ts) -> date:
    """ET calendar date of a datetime/Timestamp (tz-aware or naive-UTC)."""
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = pytz.utc.localize(ts)
        return ts.astimezone(ET).date()
    return ts


def sharpe_from_returns(returns: list[float]) -> float:
    """Annualised Sharpe (sqrt(252)), sample std, zero risk-free rate."""
    n = len(returns)
    if n < 2:
        return 0.0
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / (n - 1)
    std = math.sqrt(var)
    return (mean / std) * math.sqrt(TRADING_DAYS) if std > 1e-15 else 0.0


def daily_equity_series(daily_pnl: list[float], start_equity: float) -> list[float]:
    eq, out = start_equity, []
    for p in daily_pnl:
        eq += p
        out.append(eq)
    return out


def _series_stats(daily_pnl: list[float], start_equity: float) -> tuple[float, float, float]:
    """(sharpe, max_dd_pct, final_equity) from a daily P&L list (flat days = 0)."""
    equity = daily_equity_series(daily_pnl, start_equity)
    returns, prev = [], start_equity
    for e in equity:
        returns.append((e - prev) / prev if prev > 0 else 0.0)
        prev = e
    peak, max_dd = start_equity, 0.0
    for e in equity:
        peak = max(peak, e)
        if peak > 0:
            max_dd = max(max_dd, (peak - e) / peak * 100)
    final = equity[-1] if equity else start_equity
    return sharpe_from_returns(returns), max_dd, final


def daily_pnl(trades: list[Trade], dates: list[date],
              closes: Optional[dict[str, dict[date, float]]] = None) -> list[float]:
    """
    Per-day P&L over `dates` (sorted trading dates).  Days without activity are
    0.  With `closes` ({symbol: {date: close}}) open positions are marked to
    market each close; all trade costs are booked on the exit day.  Without
    closes (or for a symbol lacking them) the whole P&L lands on the exit day.
    """
    idx = {d: i for i, d in enumerate(dates)}
    pnl = [0.0] * len(dates)
    if not dates:
        return pnl

    def clip(d: date) -> int:
        if d in idx:
            return idx[d]
        # nearest following trading date (or last)
        for j, dd in enumerate(dates):
            if dd >= d:
                return j
        return len(dates) - 1

    for t in trades:
        i0, i1 = clip(to_date(t.entry_time)), clip(to_date(t.exit_time))
        sign = 1.0 if t.direction == "long" else -1.0
        sym_closes = (closes or {}).get(t.symbol)
        if sym_closes is None or i0 == i1:
            pnl[i1] += t.gross_pnl - t.costs
            continue
        prev_ref = t.entry_price
        for k in range(i0, i1 + 1):
            cur = t.exit_price if k == i1 else sym_closes.get(dates[k], prev_ref)
            pnl[k] += sign * (cur - prev_ref) * t.qty
            prev_ref = cur
        pnl[i1] -= t.costs
    return pnl


def compute_metrics(trades: list[Trade], dates: list[date],
                    closes: Optional[dict[str, dict[date, float]]] = None,
                    starting_cash: float = STARTING_CASH,
                    lo: int = 0, hi: Optional[int] = None) -> Metrics:
    """
    Metrics over dates[lo:hi].  Trades are attributed to the segment by EXIT
    date; the segment's starting equity includes P&L earned before `lo`, so
    in-/out-of-sample returns stay on a continuous equity path.
    """
    hi = len(dates) if hi is None else hi
    full = daily_pnl(trades, dates, closes)
    start_eq = starting_cash + sum(full[:lo])
    seg = full[lo:hi]
    seg_dates = set(dates[lo:hi])
    seg_trades = [t for t in trades if to_date(t.exit_time) in seg_dates]

    sharpe, max_dd, final = _series_stats(seg, start_eq)
    wins = [t.net_pnl for t in seg_trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in seg_trades if t.net_pnl <= 0]
    n = len(seg_trades)
    gl = abs(sum(losses))
    pf = (sum(wins) / gl) if gl > 0 else (float("inf") if wins else 0.0)
    return Metrics(
        start_equity=start_eq, final_equity=final, net_pnl=final - start_eq,
        return_pct=(final / start_eq - 1) * 100 if start_eq else 0.0,
        sharpe=sharpe, max_dd_pct=max_dd, n_trades=n,
        win_rate=(len(wins) / n * 100) if n else 0.0,
        avg_net=(sum(t.net_pnl for t in seg_trades) / n) if n else 0.0,
        profit_factor=pf, n_days=len(seg),
    )


def buy_and_hold_metrics(dates: list[date], opens: dict[date, float],
                         closes: dict[date, float],
                         starting_cash: float = STARTING_CASH,
                         lo: int = 0, hi: Optional[int] = None,
                         model: CostModel = COSTS) -> Metrics:
    """
    Buy-and-hold over dates[lo:hi]: buy at the first day's open (+slippage),
    mark at each close, sell at the last close (-slippage, TAF, SEC).
    """
    hi = len(dates) if hi is None else hi
    seg = dates[lo:hi]
    if not seg:
        return Metrics(starting_cash, starting_cash, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0)
    buy_px = apply_slippage("buy", opens[seg[0]], False, model)
    shares = starting_cash / buy_px
    pnl, prev_val = [], starting_cash
    for k, d in enumerate(seg):
        val = shares * closes[d]
        if k == len(seg) - 1:
            sell_px = apply_slippage("sell", closes[d], False, model)
            val = shares * sell_px - sell_leg_fees(shares, sell_px, model)
        pnl.append(val - prev_val)
        prev_val = val
    sharpe, max_dd, final = _series_stats(pnl, starting_cash)
    return Metrics(
        start_equity=starting_cash, final_equity=final, net_pnl=final - starting_cash,
        return_pct=(final / starting_cash - 1) * 100, sharpe=sharpe,
        max_dd_pct=max_dd, n_trades=1, win_rate=100.0 if final > starting_cash else 0.0,
        avg_net=final - starting_cash, profit_factor=float("inf") if final > starting_cash else 0.0,
        n_days=len(seg),
    )


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def metrics_line(label: str, m: Metrics, bench: Optional[Metrics] = None, width: int = 20) -> str:
    pf = f"{m.profit_factor:5.2f}" if m.profit_factor != float("inf") else "  inf"
    s = (f"  {label:<{width}s} ret={m.return_pct:+7.2f}%  Sharpe={m.sharpe:5.2f}  "
         f"maxDD=-{m.max_dd_pct:5.2f}%  trades={m.n_trades:4d}  win={m.win_rate:5.1f}%  "
         f"avgNet=${m.avg_net:+8.2f}  PF={pf}")
    if bench is not None:
        s += f"  excess={m.return_pct - bench.return_pct:+7.2f}%"
    return s


def print_benchmark(bench: Metrics, label: str = "buy&hold SPY") -> None:
    print(f"  {label}: return={bench.return_pct:+.2f}%  Sharpe={bench.sharpe:.2f}  "
          f"maxDD=-{bench.max_dd_pct:.2f}%  (same window, {bench.n_days} days)")
