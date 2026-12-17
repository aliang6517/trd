"""Shared machinery: minute-grid loader, trade engine, portfolio sim, stats, placebo."""
import os
import numpy as np, pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
HOLDOUT = pd.Timestamp("2026-01-01")
N = 390  # bars 09:30..15:59 ; index i <-> 09:30 + i min
RF = 0.04
COST_SIDE_BPS = {"SPY": 2.0, "QQQ": 2.0, "TQQQ": 3.0}

def load(sym="SPY"):
    """Return dict of (ndays,390) arrays (ffilled; missing bars flat at prior close), dates, prevclose, sigma."""
    df = pd.read_pickle(f"{D}/{sym}.pkl").tz_convert("America/New_York")
    df = df.between_time("09:30", "15:59")
    days = sorted(set(df.index.date))
    O = np.full((len(days), N), np.nan); H = O.copy(); L = O.copy(); C = O.copy(); V = np.zeros((len(days), N))
    di = {d: i for i, d in enumerate(days)}
    r = np.array([di[d] for d in df.index.date]); m = (df.index.hour * 60 + df.index.minute - 570).values
    O[r, m] = df.open.values; H[r, m] = df.high.values; L[r, m] = df.low.values; C[r, m] = df.close.values; V[r, m] = df.volume.values
    ok = ~np.isnan(C[:, 389]) & ~np.isnan(C[:, :5]).all(1) & (np.isfinite(C).sum(1) >= 300)
    O, H, L, C, V = O[ok], H[ok], L[ok], C[ok], V[ok]; days = [d for d, k in zip(days, ok) if k]
    for i in range(len(days)):                       # ffill closes, flat fill O/H/L
        c = pd.Series(C[i]).ffill().bfill().values; C[i] = c
        miss = np.isnan(O[i]); O[i, miss] = np.r_[c[0], c[:-1]][miss]; H[i, miss] = O[i, miss]; L[i, miss] = O[i, miss]
        O[i] = np.where(np.isnan(O[i]), c, O[i]); H[i] = np.where(np.isnan(H[i]), c, H[i]); L[i] = np.where(np.isnan(L[i]), c, L[i])
    prev = np.r_[np.nan, C[:-1, 389]]
    dret = C[:, 389] / prev - 1
    sig = pd.Series(dret).shift(1).rolling(20, min_periods=15).std().values   # trailing, excludes today
    return dict(O=O, H=H, L=L, C=C, V=V, dates=pd.DatetimeIndex(days), prev=prev, sig=sig, sym=sym)

def run_trades(d, direction, e, x, stop=0.01, cost_side=None):
    """direction: (ndays,) in {-1,0,1}. Enter at OPEN of bar e (signal bar e-1), exit at OPEN of bar x (x<=389)
    or CLOSE of bar 389 if x==390. Stop (fraction of entry) checked intrabar on bars e..x-1; fill at stop price
    (or the bar open if it gapped through). Returns gross, net returns (nan = no trade)."""
    cs = COST_SIDE_BPS[d["sym"]] if cost_side is None else cost_side
    O, H, L, C = d["O"], d["H"], d["L"], d["C"]
    ent = O[:, e]; ex = C[:, 389] if x >= 390 else O[:, x]
    last = 390 if x >= 390 else x
    lo = L[:, e:last].min(1); hi = H[:, e:last].max(1)
    ret = direction * (ex / ent - 1)
    if stop:
        # approximate stop fill at the stop price (exact bar-of-hit; ignore gap-through since 1-min)
        hit = np.where(direction > 0, lo <= ent * (1 - stop), np.where(direction < 0, hi >= ent * (1 + stop), False))
        ret = np.where(hit, -stop, ret)
    gross = np.where(direction != 0, ret, np.nan)
    cost = 2 * max(cs, 0.01 / np.nanmean(ent) * 1e4) / 1e4
    net = gross - cost
    return gross, net, last - e  # hold minutes

def pdt_filter(trade_mask):
    """Greedy causal PDT: at most 3 day trades in any rolling 5-trading-day window."""
    out = np.zeros_like(trade_mask, dtype=bool)
    for i in range(len(trade_mask)):
        if trade_mask[i] and out[max(0, i - 4):i].sum() < 3:
            out[i] = True
    return out

def daily_returns(net, mask, frac, hold_min, lev=1.0, cost_rt=None, gross=None):
    """Daily strategy return series (cash yield on idle capital + trade PnL)."""
    pnl = np.where(mask & np.isfinite(net), net, 0.0) * frac * lev
    return pnl + RF / 252

def metrics(r, hold_frac_exposure=0.0, years=None):
    """r: daily returns incl. cash yield."""
    r = np.asarray(r); n = len(r)
    eq = np.cumprod(1 + r); yrs = n / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    ex = r - RF / 252
    sh = ex.mean() / ex.std(ddof=1) * np.sqrt(252) if ex.std() > 0 else 0.0
    dd = (eq / np.maximum.accumulate(np.r_[1, eq])[1:] - 1).min()
    return dict(CAGR=cagr, Sharpe=sh, MaxDD=dd)

def boot_t(x, block=5, B=2000, seed=0):
    """Moving-block bootstrap t-stat of the mean of daily PnL series x."""
    rng = np.random.default_rng(seed); x = np.asarray(x); n = len(x)
    if x.std() == 0: return 0.0
    nb = int(np.ceil(n / block)); starts = rng.integers(0, n - block + 1, (B, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :n]
    means = x[idx].mean(1)
    return x.mean() / means.std()

def naive_t(x):
    x = np.asarray(x); return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else 0.0

def placebo(d, direction, e, x, idx, stop=0.01, draws=1000, seed=1):
    """idx: day indices to evaluate on. Two placebos on mean net bps/trade:
    (a) same n trades & long/short counts on random days, same clock times
    (b) same trade days & directions, random entry minute with same hold length.
    Returns percentiles of the real result and real mean."""
    rng = np.random.default_rng(seed)
    g, net, hold = run_trades(d, direction, e, x, stop)
    sel = np.array([i for i in idx if direction[i] != 0])
    n = len(sel)
    if n < 5: return dict(real=np.nan, pct_days=np.nan, pct_time=np.nan, n=n)
    real = np.nanmean(net[sel])
    nl = (direction[sel] > 0).sum()
    # (a) random days, random direction with same counts. net per day for long and short unit returns
    gl, nl_net, _ = run_trades(d, np.ones(len(direction)), e, x, stop)
    gs, ns_net, _ = run_trades(d, -np.ones(len(direction)), e, x, stop)
    idx = np.asarray(idx)
    a = np.empty(draws)
    for k in range(draws):
        ch = rng.choice(idx, n, replace=False); lg = ch[:nl]; sh = ch[nl:]
        a[k] = (nl_net[lg].sum() + ns_net[sh].sum()) / n
    # (b) random entry time, same hold, same days & directions
    b = np.empty(draws); dirs = direction[sel]
    hold_n = hold
    for k in range(draws):
        e2 = rng.integers(1, N - hold_n - 1)
        O, C = d["O"], d["C"]
        ent = O[sel, e2]; ex = O[sel, e2 + hold_n]
        b[k] = np.mean(dirs * (ex / ent - 1) - (g[sel] - net[sel]).mean())
    return dict(real=real * 1e4, pct_days=(a < real).mean() * 100, pct_time=(b < real).mean() * 100, n=n)


def run_events(d, days, e_arr, dir_arr, x, stop=0.01, cost_side=None):
    """Per-trade engine for event-timed entries (arrays aligned). Returns (gross, net, unit_long_ret)."""
    cs = COST_SIDE_BPS[d["sym"]] if cost_side is None else cost_side
    O, H, L, C = d["O"], d["H"], d["L"], d["C"]
    T = len(days); g = np.full(T, np.nan); u = np.full(T, np.nan)
    for k in range(T):
        i, e, s = days[k], e_arr[k], dir_arr[k]
        if s == 0 or e >= x or e >= N: continue
        ent = O[i, e]; last = 390 if x >= 390 else x
        ex = C[i, 389] if x >= 390 else O[i, x]
        u[k] = ex / ent - 1
        r = s * u[k]
        if stop and ((s > 0 and L[i, e:last].min() <= ent * (1 - stop)) or (s < 0 and H[i, e:last].max() >= ent * (1 + stop))):
            r = -stop
        g[k] = r
    cost = 2 * max(cs, 0.01 / np.nanmean(O[days, 0]) * 1e4) / 1e4
    return g, g - cost, u
