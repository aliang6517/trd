"""Trading rule + backtest + stats. Long-only, daily decision at close t, earn close t->t+1."""
import numpy as np, pandas as pd
RF = 0.04
SCALE = 0.10      # weight = clip((p-thr)/SCALE, 0, 1)
THRS = (0.50, 0.55, 0.60, 0.65)
SIGN_SETS = [(k, t, s) for k in ("linear", "lgbm") for t in ("sign1", "sign5") for s in ("pooled", "persym")]
CUT = pd.Timestamp("2022-01-01")


def mats(panel_or_preds, close):
    ret = close.pct_change().shift(-1)          # y1 matrix: close t -> t+1
    cost_bp = np.maximum(2e-4, 0.01 / close)    # max(2bp, $0.01/share) of notional (adj. prices overstate old costs: conservative)
    return ret, cost_bp


def pivot_pred(pr):
    return pr.pivot(index="date", columns="sym", values="pred")


def strat_returns(P, ret, cost, thr, universe="panel", lev_cost=1.0):
    """P: date x sym pred matrix. Returns (daily net return series, weights df)."""
    cols = list(P.columns) if universe == "panel" else ["SPY"]
    P = P[cols]
    w = ((P - thr) / SCALE).clip(0, 1).fillna(0.0)
    if universe == "panel":
        w = w / len(cols)
    r = ret.reindex(P.index)[cols]
    c = cost.reindex(P.index)[cols]
    dw = w.diff().abs()
    dw.iloc[0] = w.iloc[0]
    cash_w = 1 - w.sum(axis=1)
    gross = (w * r.fillna(0)).sum(axis=1) + cash_w * RF / 252 - (dw * c).sum(axis=1) * lev_cost
    return gross.where(r.notna().any(axis=1)).dropna(), w


def bench(ret, P, universe="panel"):
    cols = list(P.columns) if universe == "panel" else ["SPY"]
    return ret.reindex(P.index)[cols].mean(axis=1).dropna()


def nw_t(x, lag=10):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    m = x.mean()
    e = x - m
    s = e @ e / n
    for l in range(1, lag + 1):
        s += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l]) / n
    return m / np.sqrt(s / n)


def block_boot_t(x, block=10, reps=2000, seed=0):
    x = np.asarray(x, float)
    n = len(x)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    means = x[idx].mean(axis=1)
    se = means.std()
    return x.mean() / se if se > 0 else np.nan


def excess_vs_matched(sr, w, b):
    """strategy return minus (avg exposure x benchmark) minus (1-avg exposure) x cash: exposure-matched alpha."""
    e = w.sum(axis=1).reindex(sr.index).mean()
    if w.shape[1] == 1:
        e = w.iloc[:, 0].reindex(sr.index).mean()
    return sr - (e * b.reindex(sr.index) + (1 - e) * RF / 252)


def perf(r, expo=None, trades=None):
    r = pd.Series(r).dropna()
    n = len(r)
    eq = (1 + r).cumprod()
    yrs = n / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    ex = r - RF / 252
    sh = ex.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    return dict(CAGR=cagr, Sharpe=sh, MaxDD=dd, Expo=expo, Trd_yr=trades, N=n)


def trades_per_year(w, idx):
    ch = (w.diff().abs() > 0.005).sum(axis=1)
    ch.iloc[0] = 0
    ch = ch.reindex(idx)
    return ch.sum() / (len(idx) / 252)


def evaluate(P, ret, cost, thr, universe, lo, hi):
    sr, w = strat_returns(P, ret, cost, thr, universe)
    b = bench(ret, P, universe)
    m = (sr.index >= lo) & (sr.index < hi)
    sr, bw = sr[m], w[(w.index >= lo) & (w.index < hi)]
    bb = b.reindex(sr.index)
    ex = excess_vs_matched(sr, bw, bb)
    expo = bw.sum(axis=1).mean()
    out = perf(sr, expo, trades_per_year(bw, sr.index))
    out["alpha_ann"] = ex.mean() * 252
    out["alpha_t_nw"] = nw_t(ex.values)
    out["sr_t_nw"] = nw_t((sr - RF / 252).values)
    return out, sr, ex, bw
