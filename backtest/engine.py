"""
Shared intraday bar-replay engine used by backtest/main.py, osb.py, mdr.py and
atf.py.  Strategies in algo/ are untouched; this module only decides WHEN and
AT WHAT PRICE their signals fill (see backtest/fills.py for the conventions).

Per bar t, per (strategy, symbol) slot:
  1. fills queued from bar t-1 execute at bar t's OPEN (entry or exit)
  2. a held position is checked intrabar against its stop/target with the
     bar's high/low (gap-through fills at the open, stop beats target)
  3. strategy.check_exit() / strategy.on_bars() run on bar t's close; any
     resulting exit/entry is QUEUED and fills at bar t+1's open
  4. last bar of a session: intraday-only strategies are flattened at that
     bar's close (a pre-scheduled MOC-style flatten, no next bar exists)

Market-on-close strategies (MOC_STRATEGIES, currently oversold_bounce, which
decides at 15:50 ET) instead fill at the SESSION CLOSE (last bar's close) plus
CostModel.moc_extra_slippage.  Assumption: the 15:50 decision is made before
the MOC cut-off, and the fill is the official close.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Callable, Optional

from backtest.fills import (COSTS, ET, CostModel, Trade, build_trade,
                            resolve_stop_target)
from core.models import Bar, OpenPosition

MOC_STRATEGIES = frozenset({"oversold_bounce"})
# Strategies whose signal carries a take_profit that their own check_exit() never
# enforces (informational only); the harness must not invent a target for them.
NO_TARGET_STRATEGIES = frozenset({"oversold_bounce", "vwap_trend"})

# Legacy sizer: sizer(signal, reference_price, available_equity) -> qty (<= 0 means skip)
# With `rules`: sizer(signal, reference_price, equity, gross_room) -> qty (<= 0 means skip)
Sizer = Callable[..., float]


@dataclass
class PortfolioRules:
    """Live-risk-service parity: opposite-direction block + gross exposure cap."""
    max_gross_pct: float          # cap on total gross notional as a fraction of equity
    block_opposite: bool = True   # Alpaca nets per symbol: no opposite-side entries


def group_sessions(bars: list[Bar]) -> list[tuple[date, dict[str, list[Bar]]]]:
    """Group bars into chronological (ET date, {symbol: [bars]}) sessions."""
    by_date: dict[date, dict[str, list[Bar]]] = defaultdict(lambda: defaultdict(list))
    for b in bars:
        by_date[b.timestamp.astimezone(ET).date()][b.symbol].append(b)
    out = []
    for d in sorted(by_date):
        syms = {s: sorted(v, key=lambda x: x.timestamp) for s, v in by_date[d].items()}
        out.append((d, syms))
    return out


def session_series(sessions) -> tuple[list[date], dict[str, dict[date, float]], dict[str, dict[date, float]]]:
    """(dates, opens[symbol][date], closes[symbol][date]) from grouped sessions."""
    dates, opens, closes = [], defaultdict(dict), defaultdict(dict)
    for d, syms in sessions:
        dates.append(d)
        for s, bl in syms.items():
            opens[s][d] = float(bl[0].open)
            closes[s][d] = float(bl[-1].close)
    return dates, dict(opens), dict(closes)


@dataclass
class _Pos:
    direction: str
    qty: float
    entry_ref: float
    stop: float
    target: float
    signal_target: float
    entry_time: datetime
    strength: float
    entry_moc: bool
    trade_id: str


@dataclass
class _Queued:
    reason: str = ""
    signal: object = None


@dataclass
class _Slot:
    strategy: object
    symbol: str
    moc: bool
    pos: Optional[_Pos] = None
    pending_entry: Optional[_Queued] = None
    pending_exit: Optional[_Queued] = None


def run_intraday(sessions, strategies_by_symbol: dict[str, list], sizer: Sizer,
                 starting_cash: float, model: CostModel = COSTS,
                 moc_names=MOC_STRATEGIES,
                 rules: Optional[PortfolioRules] = None) -> list[Trade]:
    """
    Replay grouped sessions through the strategies.  All slots share one capital
    pool: available equity for sizing = realised equity minus notional of every
    currently open position (legacy sizer), or, when `rules` is given, the
    realised equity plus the remaining gross-exposure room (live parity).  For a standalone run pass a single strategy.
    """
    slots: dict[str, list[_Slot]] = {
        sym: [_Slot(s, sym, getattr(s, "name", "") in moc_names) for s in strats]
        for sym, strats in strategies_by_symbol.items()
    }
    all_slots = [sl for v in slots.values() for sl in v]
    trades: list[Trade] = []
    realized = [starting_cash]
    last_session = sessions[-1][0] if sessions else None

    def available() -> float:
        open_notional = sum(s.pos.qty * s.pos.entry_ref for s in all_slots if s.pos)
        return max(realized[0] - open_notional, 0.0)

    def enter(sl: _Slot, signal, ref: float, bar: Bar, moc: bool) -> None:
        if rules is None:
            qty = sizer(signal, ref, available())
        else:
            if rules.block_opposite and any(
                    o.pos and o.symbol == sl.symbol and o.pos.direction != signal.direction
                    for o in all_slots):
                return
            gross = sum(o.pos.qty * o.pos.entry_ref for o in all_slots if o.pos)
            room = rules.max_gross_pct * realized[0] - gross
            if room <= 0:
                return
            qty = sizer(signal, ref, realized[0], room)
        if qty is None or qty <= 0:
            return
        sl.pos = _Pos(direction=signal.direction, qty=qty, entry_ref=ref,
                      stop=float(signal.stop_loss),
                      target=(0.0 if sl.strategy.name in NO_TARGET_STRATEGIES
                              else float(signal.take_profit)),
                      signal_target=float(signal.take_profit),
                      entry_time=bar.timestamp, strength=signal.strength,
                      entry_moc=moc, trade_id=str(bar.timestamp.timestamp()))

    def leave(sl: _Slot, ref: float, bar: Bar, reason: str, moc: bool) -> None:
        p = sl.pos
        t = build_trade(sl.strategy.name, p.direction, sl.symbol, p.entry_time,
                        bar.timestamp, p.entry_ref, ref, p.qty, reason,
                        strength=p.strength, entry_moc=p.entry_moc,
                        exit_moc=moc, model=model)
        trades.append(t)
        realized[0] += t.net_pnl
        sl.pos = None
        sl.pending_exit = None

    def as_open_position(sl: _Slot) -> OpenPosition:
        p = sl.pos
        return OpenPosition(
            symbol=sl.symbol, direction=p.direction, qty=Decimal(str(p.qty)),
            entry_price=Decimal(str(p.entry_ref)), stop_loss=Decimal(str(p.stop)),
            take_profit=Decimal(str(p.signal_target)), opened_at=p.entry_time,
            strategy=sl.strategy.name, trade_id=p.trade_id)

    for session_date, by_sym in sessions:
        is_last_session = session_date == last_session
        for symbol, strat_slots in slots.items():
            bars = by_sym.get(symbol)
            if not bars:
                continue
            n = len(bars)
            for i, bar in enumerate(bars):
                is_last_bar = i == n - 1
                o, h, l, c = (float(bar.open), float(bar.high),
                              float(bar.low), float(bar.close))
                bd = {symbol: bar}

                for sl in strat_slots:
                    strat = sl.strategy
                    closed = False

                    # 1) queued orders fill at this bar's open
                    if sl.pos is None and sl.pending_entry and not sl.moc:
                        enter(sl, sl.pending_entry.signal, o, bar, False)
                        sl.pending_entry = None
                    elif sl.pos is not None and sl.pending_exit and not sl.moc:
                        leave(sl, o, bar, sl.pending_exit.reason, False)
                        closed = True

                    # 2) intrabar stop / target
                    if sl.pos is not None and not closed:
                        hit = resolve_stop_target(sl.pos.direction, o, h, l,
                                                  sl.pos.stop, sl.pos.target)
                        if hit:
                            leave(sl, hit[1], bar, hit[0], False)
                            closed = True

                    # 3) strategy logic on this bar's close
                    if sl.pos is not None:
                        reason = strat.check_exit(bd, as_open_position(sl))
                        if reason and sl.pending_exit is None:
                            sl.pending_exit = _Queued(reason=reason)
                        if is_last_bar:
                            overnight = getattr(strat, "allow_overnight", False)
                            forced = (not overnight) or is_last_session
                            if sl.pending_exit and (sl.moc or forced):
                                leave(sl, c, bar, sl.pending_exit.reason, sl.moc)
                            elif forced:
                                leave(sl, c, bar, "session_end", sl.moc)
                    else:
                        signal = strat.on_bars(bd, open_position=None)
                        if is_last_bar:
                            if sl.pending_entry and sl.moc:
                                enter(sl, sl.pending_entry.signal, c, bar, True)
                                sl.pending_entry = None
                        elif signal is not None and sl.pending_entry is None:
                            sl.pending_entry = _Queued(signal=signal)

                    # (a pending non-MOC entry never survives its session)
                    if is_last_bar and sl.pending_entry and not sl.moc:
                        sl.pending_entry = None
    return trades
