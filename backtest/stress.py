"""
Adversarial stress test of the live strategies (gap_fill, vwap_trend,
pm_momentum, oversold_bounce) on ~3 years of SIP 1-min SPY bars.

Usage:  python -m backtest.stress [--days 1095] [--workers 6] [--refetch]

Reuses backtest.main (fetch_bars, fetch_daily_closes, _make_strategies,
make_sizer, make_rules), backtest.fills (CostModel, compute_metrics) and
backtest.engine (run_intraday, group_sessions).  Bars are cached in a pickle
under $CLAUDE_JOB_DIR/tmp (else /tmp).  Writes backtest/stress_report.md.

Every strategy runs STANDALONE on its own $100k over the full window; the
per-365-day blocks are slices of that single continuous run (compute_metrics
lo/hi, equity path continuous), blocks attributed by exit date.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import pickle
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import date, timedelta

import numpy as np

from backtest.engine import group_sessions, run_intraday, session_series
from backtest.fills import (COSTS, ET, STARTING_CASH, CostModel, Trade,
                            compute_metrics, daily_pnl, to_date)
from backtest import main as bm
from config import config

LIVE = ["gap_fill", "vwap_trend", "pm_momentum", "oversold_bounce"]
SYMBOL = "SPY"

# (config attr, kind): bounds are derived at runtime from the LIVE config value
# (which .env may override), +-25% (integers: +-1 unit when 25% is < 1.5 units).
PERTURB = {
    "gap_fill": [("GAP_MIN_PCT", "pct"), ("GAP_STOP_MULT", "pct"), ("GAP_EXIT_HOUR", "int1")],
    "vwap_trend": [("ATF_SLOPE_THRESHOLD", "pct"), ("ATF_STOP_SIGMA", "pct"), ("ATF_EXHAUSTION_SIGMA", "pct")],
    "pm_momentum": [("PMM_MIN_MOVE_PCT", "pct"), ("PMM_TARGET_MULT", "pct"), ("PMM_MAX_MOVE_PCT", "pct")],
    "oversold_bounce": [("OSB_RSI_ENTRY", "pct"), ("OSB_MAX_HOLD_DAYS", "int1"), ("OSB_MA_PERIOD", "pctint")],
}


def bounds(attr, kind):
    base = getattr(config, attr)
    if kind == "int1":
        return base - 1, base + 1
    if kind == "pctint":
        return int(round(base * 0.75)), int(round(base * 1.25))
    return base * 0.75, base * 1.25


_G: dict = {}   # shared (fork-inherited) data


def cache_path() -> str:
    base = os.path.join(os.environ["CLAUDE_JOB_DIR"], "tmp") if os.environ.get("CLAUDE_JOB_DIR") else "/tmp"
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "stress_bars.pkl")


def load_data(days: int, refetch: bool):
    p = cache_path()
    if os.path.exists(p) and not refetch:
        print(f"Using cached bars {p}")
        with open(p, "rb") as f:
            return pickle.load(f)
    bars = bm.fetch_bars(days, [SYMBOL])
    if not bars:
        sys.exit("No bars returned.")
    first = bars[0].timestamp.astimezone(ET).replace(hour=0, minute=0, second=0, microsecond=0)
    dc = bm.fetch_daily_closes(400, SYMBOL, end=first)
    data = (bars, {SYMBOL: dc})
    with open(p, "wb") as f:
        pickle.dump(data, f)
    return data


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def run_job(job):
    """job = (key, strat|'combined', slip_mult, patch dict) -> (key, trades)"""
    key, strat, mult, patch = job
    old = {k: getattr(config, k) for k in patch}
    try:
        for k, v in patch.items():
            setattr(config, k, v)
        model = replace(COSTS, slippage_per_share=COSTS.slippage_per_share * mult,
                        moc_extra_slippage=COSTS.moc_extra_slippage * mult)
        only = None if strat == "combined" else strat
        include = set(LIVE) if strat == "combined" else None
        strategies = {SYMBOL: [s for s in bm._make_strategies(SYMBOL, _G["dc"][SYMBOL], only=only)
                               if include is None or s.name in include]}
        trades = run_intraday(_G["sessions"], strategies, bm.make_sizer(), STARTING_CASH,
                              model=model, rules=bm.make_rules())
        return key, trades
    finally:
        for k, v in old.items():
            setattr(config, k, v)


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

def equity_at_entry(trades: list[Trade]) -> dict[int, float]:
    """Realised equity just before each trade's entry (standalone run)."""
    ev = []
    for i, t in enumerate(trades):
        ev.append((t.exit_time, 1, i))
        ev.append((t.entry_time, 0, i))
    ev.sort(key=lambda x: (x[0], x[1]))
    eq, out = STARTING_CASH, {}
    for _, kind, i in ev:
        if kind == 0:
            out[i] = eq
        else:
            eq += trades[i].net_pnl
    return out


def daily_returns(trades, dates, closes) -> np.ndarray:
    pnl = daily_pnl(trades, dates, closes)
    eq, prev, rets = STARTING_CASH, STARTING_CASH, []
    for p in pnl:
        eq += p
        rets.append((eq - prev) / prev)
        prev = eq
    return np.array(rets)


def sharpe(r: np.ndarray) -> float:
    s = r.std(ddof=1)
    return float(r.mean() / s * math.sqrt(252)) if s > 1e-15 else 0.0


def boot_ci(r: np.ndarray, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(r), size=(n, len(r)))
    s = r[idx]
    sd = s.std(axis=1, ddof=1)
    sh = np.where(sd > 1e-15, s.mean(axis=1) / np.where(sd > 1e-15, sd, 1) * math.sqrt(252), 0.0)
    return float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5)), float((sh <= 0).mean())


def pf_of(trades):
    w = sum(t.net_pnl for t in trades if t.net_pnl > 0)
    l = abs(sum(t.net_pnl for t in trades if t.net_pnl <= 0))
    return w / l if l > 0 else (float("inf") if w > 0 else 0.0)


def fmt_pf(x):
    return "inf" if x == float("inf") else f"{x:.2f}"


def tbl(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def reason_key(r: str) -> str:
    return r.split(" (")[0]


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1095)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--refetch", action="store_true")
    args = ap.parse_args()
    workers = min(args.workers, 6)

    bars, dc = load_data(args.days, args.refetch)
    sessions = group_sessions(bars)
    dates, opens, closes = session_series(sessions)
    _G.update(sessions=sessions, dc=dc)

    # regular-session close per date (for regime); 16:00 ET cutoff
    reg_close = {}
    for d, syms in sessions:
        rb = [b for b in syms[SYMBOL] if (b.timestamp.astimezone(ET).hour, b.timestamp.astimezone(ET).minute) < (16, 0)
              and (b.timestamp.astimezone(ET).hour, b.timestamp.astimezone(ET).minute) >= (9, 30)]
        if rb:
            reg_close[d] = float(rb[-1].close)
    rc_dates = sorted(reg_close)
    regime = {}
    for i, d in enumerate(rc_dates):
        if i < 21:
            regime[d] = "n/a"
            continue
        ret = reg_close[rc_dates[i - 1]] / reg_close[rc_dates[i - 21]] - 1
        regime[d] = "up" if ret > 0.02 else ("down" if ret < -0.02 else "flat")
    spy_open, spy_close = opens[SYMBOL], closes[SYMBOL]

    # ---- jobs
    names = LIVE + ["combined"]
    jobs = [((n, m, ()), n, m, {}) for n in names for m in (1, 2, 4)]
    for n in LIVE:
        for attr, kind in PERTURB[n]:
            lo, hi = bounds(attr, kind)
            for lab, v in (("lo", lo), ("hi", hi)):
                jobs.append(((n, 1, (attr, lab, v)), n, 1, {attr: v}))
    print(f"{len(jobs)} backtest jobs over {len(dates)} sessions {dates[0]} -> {dates[-1]} using {workers} workers")
    ctx = mp.get_context("fork")
    res = {}
    with ctx.Pool(workers) as pool:
        for k, (key, tr) in enumerate(pool.imap_unordered(run_job, jobs), 1):
            res[key] = tr
            print(f"  [{k}/{len(jobs)}] done {key[0]} x{key[1]} {key[2]} trades={len(tr)}", flush=True)

    # ---- blocks (365 calendar days from the end)
    end = dates[-1]
    b3 = [i for i, d in enumerate(dates) if d > end - timedelta(days=365)]
    b2 = [i for i, d in enumerate(dates) if end - timedelta(days=730) < d <= end - timedelta(days=365)]
    b1 = [i for i, d in enumerate(dates) if d <= end - timedelta(days=730)]
    blocks = [("Y1 (oldest)", b1), ("Y2", b2), ("Y3 (contaminated, latest)", b3)]
    blocks = [(n, ix) for n, ix in blocks if ix]
    cov = (end - dates[0]).days
    L = []
    L.append("# Stress report: live strategies, standalone $100k each")
    L.append(f"\nData: SPY SIP 1-min, {dates[0]} -> {end} ({len(dates)} sessions, {cov} calendar days; requested {args.days}). "
             f"Sizing: risk 0.5%/trade, maxpos 30%, gross 60%. Costs: $0.01/sh/side (+$0.01 MOC extra for OSB), TAF, SEC, 0.3%/yr borrow. "
             f"Blocks are slices of one continuous run, trades attributed by exit date.")
    if cov < args.days - 30:
        L.append(f"\n**WARNING: only {cov} days of data available vs {args.days} requested.**")
    bh = lambda ix: (spy_close[dates[ix[-1]]] / spy_open[dates[ix[0]]] - 1) * 100
    L.append("\nSPY buy&hold by block: " + ", ".join(
        f"{n} {dates[ix[0]]}..{dates[ix[-1]]} {bh(ix):+.1f}%" for n, ix in blocks) + f"; full {bh(list(range(len(dates)))):+.1f}%")

    summary = {}
    for n in names:
        tr = sorted(res[(n, 1, ())], key=lambda t: t.entry_time)
        L.append(f"\n\n## {n}\n")
        # 1. blocks
        rows = []
        for bn, ix in blocks + [("FULL", list(range(len(dates))))]:
            m = compute_metrics(tr, dates, closes, STARTING_CASH, lo=ix[0], hi=ix[-1] + 1)
            rows.append((bn, m.n_trades, f"{m.return_pct:+.2f}%", f"{m.sharpe:.2f}", f"-{m.max_dd_pct:.2f}%",
                         f"{m.win_rate:.0f}%", fmt_pf(m.profit_factor), f"{m.avg_net:+.2f}"))
        L.append("**1. Per-block (standalone)**\n")
        L.append(tbl(["block", "trades", "net ret", "Sharpe", "maxDD", "win", "PF", "avg net $"], rows))
        full_m = compute_metrics(tr, dates, closes, STARTING_CASH)
        summary[n] = {"sharpe": full_m.sharpe, "ret": full_m.return_pct}

        # 2. significance
        eq = equity_at_entry(tr)
        rets = np.array([t.net_pnl / eq[i] for i, t in enumerate(tr)]) if tr else np.array([])
        dr = daily_returns(tr, dates, closes)
        L.append("\n**2. Significance (full window)**\n")
        if len(rets) > 2:
            tstat = rets.mean() / (rets.std(ddof=1) / math.sqrt(len(rets))) if rets.std(ddof=1) > 0 else 0.0
            lo, hi, pneg = boot_ci(dr)
            L.append(tbl(["trades", "mean net $/trade", "mean ret/trade", "t-stat", "Sharpe", "boot 95% CI Sharpe", "P(Sharpe<=0)"],
                         [(len(tr), f"{np.mean([t.net_pnl for t in tr]):+.2f}", f"{rets.mean()*100:+.4f}%",
                           f"{tstat:.2f}", f"{sharpe(dr):.2f}", f"[{lo:.2f}, {hi:.2f}]", f"{pneg:.1%}")]))
            summary[n].update(t=tstat, lo=lo, hi=hi)
        else:
            L.append("too few trades")

        # 3. costs
        rows = []
        for m_ in (1, 2, 4):
            t2 = res[(n, m_, ())]
            mm = compute_metrics(t2, dates, closes, STARTING_CASH)
            rows.append((f"x{m_} (${0.01*m_:.2f}/sh/side)", mm.n_trades, f"{mm.return_pct:+.2f}%", f"{mm.sharpe:.2f}",
                         f"{sum(t.net_pnl for t in t2):+,.0f}"))
            summary[n][f"sh{m_}"] = mm.sharpe
            summary[n][f"ret{m_}"] = mm.return_pct
        L.append("\n**3. Cost sensitivity (full window)**\n")
        L.append(tbl(["slippage", "trades", "net ret", "Sharpe", "net $"], rows))

        # 4. direction split (per block + full)
        L.append("\n**4. Direction split**\n")
        rows = []
        for bn, ix in blocks + [("FULL", list(range(len(dates))))]:
            dset = set(dates[ix[0]: ix[-1] + 1])
            spy_r = bh(ix)
            for d_ in ("long", "short"):
                ts = [t for t in tr if t.direction == d_ and to_date(t.exit_time) in dset]
                if not ts:
                    rows.append((bn, d_, 0, "-", "-", "-", f"{spy_r:+.1f}%"))
                    continue
                rows.append((bn, d_, len(ts), f"{sum(t.net_pnl for t in ts):+,.0f}",
                             f"{sum(t.net_pnl > 0 for t in ts)/len(ts):.0%}", fmt_pf(pf_of(ts)), f"{spy_r:+.1f}%"))
        L.append(tbl(["block", "side", "n", "net $", "win", "PF", "SPY ret"], rows))
        fl = [t for t in tr if t.direction == "long"]
        fs = [t for t in tr if t.direction == "short"]
        pl, ps = sum(t.net_pnl for t in fl), sum(t.net_pnl for t in fs)
        spy_full = bh(list(range(len(dates))))
        flag = []
        if (pl > 0 >= ps and spy_full > 0) or (ps > 0 >= pl and spy_full < 0):
            flag.append("BETA FLAG: all edge on one side that matches SPY drift")
        elif pl > 0 >= ps or ps > 0 >= pl:
            flag.append("one-sided edge (opposite to SPY drift)")
        L.append("\nFlag: " + (flag[0] if flag else "none"))
        summary[n]["dirflag"] = flag[0] if flag else "none"

        # 5. regime
        L.append("\n**5. Regime split (SPY prior-20d return: up>+2%, down<-2%, else flat), by entry date**\n")
        rows = []
        ndays = defaultdict(int)
        for d in dates:
            ndays[regime.get(d, "n/a")] += 1
        for rg in ("up", "flat", "down", "n/a"):
            ts = [t for t in tr if regime.get(to_date(t.entry_time), "n/a") == rg]
            rows.append((rg, ndays[rg], len(ts), f"{sum(t.net_pnl for t in ts):+,.0f}",
                         f"{np.mean([t.net_pnl for t in ts]):+.2f}" if ts else "-",
                         fmt_pf(pf_of(ts)) if ts else "-"))
        L.append(tbl(["regime", "sessions", "trades", "net $", "avg net $", "PF"], rows))

        # 6. fragility
        L.append("\n**6. Parameter fragility (full-window Sharpe; base = %.2f)**\n" % full_m.sharpe)
        if n != "combined":
            rows = []
            minsh = full_m.sharpe
            for attr, kind in PERTURB[n]:
                lo_, hi_ = bounds(attr, kind)
                shs = []
                for lab, v in (("lo", lo_), ("hi", hi_)):
                    t2 = res[(n, 1, (attr, lab, v))]
                    mm = compute_metrics(t2, dates, closes, STARTING_CASH)
                    shs.append((v, mm))
                    minsh = min(minsh, mm.sharpe)
                rows.append((attr, getattr(config, attr),
                             f"{shs[0][0]:.6g}: Sh {shs[0][1].sharpe:.2f} ret {shs[0][1].return_pct:+.1f}% n={shs[0][1].n_trades}",
                             f"{shs[1][0]:.6g}: Sh {shs[1][1].sharpe:.2f} ret {shs[1][1].return_pct:+.1f}% n={shs[1][1].n_trades}"))
            L.append(tbl(["param", "base", "-25%", "+25%"], rows))
            summary[n]["minperturb"] = minsh
        else:
            L.append("n/a for combined")

        # 7. exit anatomy
        L.append("\n**7. Exit anatomy**\n")
        by = defaultdict(list)
        for t in tr:
            by[reason_key(t.exit_reason)].append(t.net_pnl)
        rows = [(r, len(v), f"{sum(v):+,.0f}", f"{np.mean(v):+.2f}", f"{sum(x > 0 for x in v)/len(v):.0%}")
                for r, v in sorted(by.items(), key=lambda kv: -len(kv[1]))]
        L.append(tbl(["exit", "n", "net $", "avg net $", "win"], rows))
        if tr:
            wins = [t.net_pnl for t in tr if t.net_pnl > 0]
            loss = [t.net_pnl for t in tr if t.net_pnl <= 0]
            nets = sorted((t.net_pnl for t in tr), reverse=True)
            tot = sum(nets)
            top5 = sum(nets[:5])
            L.append(f"\navg winner {np.mean(wins) if wins else 0:+.2f}, avg loser {np.mean(loss) if loss else 0:+.2f}, "
                     f"payoff {abs(np.mean(wins)/np.mean(loss)) if wins and loss else 0:.2f}; "
                     f"net total {tot:+,.0f}; top-5 trades {top5:+,.0f} = "
                     f"{(f'{top5/tot*100:.0f}%' if tot > 0 else 'n/a (total<=0)')} of total; total ex-top-5 {tot-top5:+,.0f}")
            summary[n]["top5ex"] = tot - top5
            summary[n]["tot"] = tot

        # 8. hold, gross edge vs cost
        if tr:
            hold = np.mean([(t.exit_time - t.entry_time).total_seconds() for t in tr]) / 3600
            notional = np.array([t.qty * t.entry_price for t in tr])
            g_bps = np.mean([t.gross_pnl / nt * 1e4 for t, nt in zip(tr, notional)])
            c_bps = np.mean([t.costs / nt * 1e4 for t, nt in zip(tr, notional)])
            ratio = g_bps / c_bps if c_bps else float("inf")
            L.append(f"\n**8. Hold / edge**: avg hold {hold:.1f} h ({hold/6.5:.2f} sessions); gross edge {g_bps:+.2f} bps/trade of notional, "
                     f"round-trip cost {c_bps:.2f} bps, gross/cost = {ratio:.2f}x"
                     + ("  **FLAG: gross edge < 2x cost**" if ratio < 2 else ""))
            summary[n]["ratio"] = ratio
            summary[n]["g_bps"] = g_bps

    # compact summary
    L.append("\n\n## Summary\n")
    rows = []
    for n in names:
        s = summary[n]
        rows.append((n, f"{s['ret']:+.1f}%", f"{s['sharpe']:.2f}", f"{s.get('t', float('nan')):.2f}",
                     f"[{s.get('lo', float('nan')):.2f}, {s.get('hi', float('nan')):.2f}]",
                     f"{s['sh2']:.2f}/{s['sh4']:.2f}", f"{s.get('minperturb', float('nan')):.2f}",
                     f"{s.get('ratio', float('nan')):.1f}x", s["dirflag"]))
    L.append(tbl(["strategy", "full ret", "Sharpe", "t", "boot CI", "Sharpe @x2/x4 slip", "min perturb Sharpe", "gross/cost", "dir flag"], rows))

    rep = "\n".join(L)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stress_report.md")
    with open(out, "w") as f:
        f.write(rep + "\n")
    print(rep)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
