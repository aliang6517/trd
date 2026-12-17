"""Shared helpers: data, backtest engine, stats, placebo, Monte Carlo."""
from pathlib import Path
import numpy as np, pandas as pd
D = Path(__file__).parent / "data"
SPLIT = pd.Timestamp("2022-01-01")
CASH = 0.04; BORROW = 0.07
def L(s):
    return pd.read_csv(D / (s.replace("^", "_") + ".csv"), index_col=0, parse_dates=True)
def close(s): return L(s).Close.rename(s)
def panel():
    syms = ["SPY","^VIX","^VIX3M","^VIX9D","^VVIX","^SKEW","SVXY","VIXY","UVXY","SSO","UPRO"]
    df = pd.concat([close(s) for s in syms], axis=1)
    df = df[df.SPY.notna()]
    return df
def backtest(ret, pos_signal, cost_bps, lag=1, lev=1.0):
    """ret: daily instrument returns. pos_signal: desired pos (0..1 or -1..1) computed from info at close t.
    Position effective for returns from t+lag onward (lag=1 => trade at close t+1, i.e. one extra day delay;
    lag=0 would be same-close execution, not used). Cost per unit |dpos| traded. Idle cash earns 4%.
    lev: scaled exposure; borrow 7% on levered part (>1x of capital)."""
    pos = pos_signal.reindex(ret.index).fillna(0).shift(lag + 1)
    # shift(lag+1): signal at close t -> position held over day t+lag+1's return (enter at close t+lag)
    # lag=1 : signal at close t, trade at close t+1, earns from t+2. (conservative)
    p = pos * lev
    dp = p.diff().abs().fillna(p.abs())
    cash = (1 - p.abs().clip(upper=1)) * CASH / 252
    borrow = (p.abs() - 1).clip(lower=0) * BORROW / 252
    r = p * ret.fillna(0) + cash - borrow - dp * cost_bps / 1e4
    return r, p
def stats(r, p=None, rf=CASH):
    r = r.dropna(); n = len(r)
    if n < 20: return dict(cagr=np.nan, sharpe=np.nan, mdd=np.nan, expo=np.nan, tpy=np.nan, t=np.nan, n=n)
    eq = (1 + r).cumprod(); yrs = n / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1
    ex = r - rf / 252
    sh = ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    out = dict(cagr=cagr, sharpe=sh, mdd=mdd, n=n, t=nw_t(ex.values))
    if p is not None:
        p = p.reindex(r.index).fillna(0)
        out["expo"] = (p.abs() > 0).mean(); out["tpy"] = (p.diff().abs().fillna(0) > 0).sum() / yrs
    return out
def nw_t(x, lags=10):
    x = np.asarray(x, float); n = len(x); m = x.mean(); e = x - m
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return m / np.sqrt(v / n) if v > 0 else np.nan
def placebo(r_fn, p, ret, cost, lag, lev, real_stat, metric="mean", n=1000, seed=0, min_shift=21):
    """Circularly shift the position series (same trades & exposure) vs the instrument returns."""
    rng = np.random.default_rng(seed); N = len(p); out = []
    pv = p.values
    for _ in range(n):
        k = rng.integers(min_shift, N - min_shift)
        ps = pd.Series(np.roll(pv, k), index=p.index)
        r, _ = backtest(ret, ps, cost, lag, lev)
        out.append(r.mean() if metric == "mean" else stats(r)["sharpe"])
    out = np.array(out)
    return (out < real_stat).mean() * 100
def block_boot_paths(r, n_paths=5000, years=5, block=10, seed=1, shock=None, pos=None, lev=1.0):
    """Stationary-ish block bootstrap of daily returns (circular blocks). Returns (P(dd>=50%), P(end>=10x), median end mult)."""
    rng = np.random.default_rng(seed); r = np.asarray(r.dropna()); N = len(r); T = years * 252
    nb = int(np.ceil(T / block)); starts = rng.integers(0, N, size=(n_paths, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % N
    paths = r[idx.reshape(n_paths, -1)[:, :T]]
    if shock is not None:
        pv = np.asarray(pos); 
        day = rng.integers(0, T, size=n_paths)
        # exposure on shock day drawn from empirical position distribution
        e = pv[rng.integers(0, len(pv), size=n_paths)]
        paths = paths.copy()
        paths[np.arange(n_paths), day] = np.maximum(-1.0, paths[np.arange(n_paths), day] + e * shock)
    eq = np.cumprod(1 + paths, axis=1)
    dd = (eq / np.maximum.accumulate(np.maximum(eq, 1e-12), axis=1) - 1).min(axis=1)
    return (dd <= -0.5).mean(), (eq[:, -1] >= 10).mean(), np.median(eq[:, -1])
def fmt(s):
    return f"{s['cagr']*100:6.1f}% | {s['sharpe']:5.2f} | {s['mdd']*100:6.1f}% | {s.get('expo',np.nan)*100:4.0f}% | {s.get('tpy',np.nan):5.1f} | {s['t']:5.2f}"
