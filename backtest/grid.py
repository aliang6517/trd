"""
Shared grid-search harness with chronological out-of-sample validation, used by
backtest/osb.py, mdr.py and atf.py.

Method
  * Each parameter combo is replayed ONCE over the full window (so strategy
    state/warm-up is continuous), then evaluated separately on the first 70% of
    sessions (in-sample, IS) and the last 30% (out-of-sample, OOS).  Trades are
    attributed to a segment by exit date; OOS equity continues from the IS path.
  * The best combo is chosen on IS Sharpe ONLY, among combos with at least
    MIN_IS_TRADES in-sample trades.  OOS stats are reported next to IS but never
    used for selection.
  * The number of combos tested is always printed.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from datetime import date
from typing import Callable

from backtest.fills import (STARTING_CASH, Metrics, Trade, buy_and_hold_metrics,
                            compute_metrics, metrics_line, print_benchmark)

IS_FRACTION = 0.70
MIN_IS_TRADES = 30

_CTX: dict = {}


@dataclass
class GridRow:
    params: dict
    is_m: Metrics
    oos_m: Metrics


def split_index(n_dates: int, frac: float = IS_FRACTION) -> int:
    return int(n_dates * frac)


def _work(params: dict) -> GridRow:
    c = _CTX
    trades = c["run_fn"](params)
    sp = c["split"]
    return GridRow(
        params=params,
        is_m=compute_metrics(trades, c["dates"], c["closes"], STARTING_CASH, 0, sp),
        oos_m=compute_metrics(trades, c["dates"], c["closes"], STARTING_CASH, sp, None),
    )


def evaluate_grid(combos: list[dict], run_fn: Callable[[dict], list[Trade]],
                  dates: list[date], closes: dict, workers: int | None = None) -> list[GridRow]:
    """Run every combo (in parallel with fork when possible) and score IS/OOS."""
    _CTX.update(run_fn=run_fn, dates=dates, closes=closes, split=split_index(len(dates)))
    workers = workers or min(6, max(1, (os.cpu_count() or 2) - 1))
    total = len(combos)
    rows: list[GridRow] = []
    if workers > 1 and "fork" in mp.get_all_start_methods():
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            for k, row in enumerate(pool.imap(_work, combos, chunksize=1), 1):
                rows.append(row)
                if k % 25 == 0 or k == total:
                    print(f"  [{k}/{total}] completed", flush=True)
    else:
        for k, p in enumerate(combos, 1):
            rows.append(_work(p))
            if k % 25 == 0 or k == total:
                print(f"  [{k}/{total}] completed", flush=True)
    return rows


def rank_in_sample(rows: list[GridRow], min_trades: int = MIN_IS_TRADES) -> list[GridRow]:
    """Eligible rows (>= min_trades IS trades) sorted by IS Sharpe, best first."""
    ok = [r for r in rows if r.is_m.n_trades >= min_trades]
    ok.sort(key=lambda r: r.is_m.sharpe, reverse=True)
    return ok


def print_grid_report(name: str, rows: list[GridRow], dates: list[date],
                      opens: dict[date, float], closes_spy: dict[date, float],
                      param_names: list[str], top_n: int = 10) -> GridRow | None:
    sp = split_index(len(dates))
    ranked = rank_in_sample(rows)

    print(f"\n{'=' * 120}")
    print(f"  {name} GRID SEARCH - {dates[0]} -> {dates[-1]}  "
          f"IS: {dates[0]} -> {dates[sp - 1]} ({sp} sessions)  "
          f"OOS: {dates[sp]} -> {dates[-1]} ({len(dates) - sp} sessions)")
    print(f"{'=' * 120}")
    print(f"  Combos tested: {len(rows)}   eligible (>= {MIN_IS_TRADES} IS trades): {len(ranked)}   "
          f"excluded: {len(rows) - len(ranked)}")

    bench_is = buy_and_hold_metrics(dates, opens, closes_spy, STARTING_CASH, 0, sp)
    bench_oos = buy_and_hold_metrics(dates, opens, closes_spy, STARTING_CASH, sp, None)

    if not ranked:
        print("  No combo reached the minimum in-sample trade count; nothing to select.\n")
        print_benchmark(bench_is, "buy&hold SPY (IS) ")
        print_benchmark(bench_oos, "buy&hold SPY (OOS)")
        return None

    print(f"\n  Top {min(top_n, len(ranked))} by IN-SAMPLE Sharpe (OOS shown for information only):")
    hdr = (f"  {'#':>3s}  {'IS Sh':>6s} {'IS ret%':>8s} {'IS n':>5s} {'IS maxDD':>8s}  |  "
           f"{'OOS Sh':>6s} {'OOS ret%':>8s} {'OOS n':>5s} {'OOS maxDD':>9s}  |  params")
    print(hdr)
    print(f"  {'-' * (len(hdr) - 2)}")
    for i, r in enumerate(ranked[:top_n], 1):
        ps = " ".join(f"{k}={r.params[k]}" for k in param_names if k in r.params)
        print(f"  {i:3d}  {r.is_m.sharpe:6.2f} {r.is_m.return_pct:+8.2f} {r.is_m.n_trades:5d} "
              f"{-r.is_m.max_dd_pct:8.2f}  |  {r.oos_m.sharpe:6.2f} {r.oos_m.return_pct:+8.2f} "
              f"{r.oos_m.n_trades:5d} {-r.oos_m.max_dd_pct:9.2f}  |  {ps}")

    best = ranked[0]
    print(f"\n  CHOSEN (best IS Sharpe, >= {MIN_IS_TRADES} IS trades):")
    for k in param_names:
        if k in best.params:
            print(f"    {k} = {best.params[k]}")
    print()
    print("  In-sample:")
    print(metrics_line("strategy (IS)", best.is_m, bench_is))
    print_benchmark(bench_is, "buy&hold SPY (IS) ")
    print("  Out-of-sample:")
    print(metrics_line("strategy (OOS)", best.oos_m, bench_oos))
    print_benchmark(bench_oos, "buy&hold SPY (OOS)")
    print()
    return best
