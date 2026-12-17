"""Shared engine: data panel, leveraged-ETF simulation, backtest, stats, placebo, MC."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.rotation.fetch import load

DEV0, DEV1, HOLD0 = "2008-01-01", "2021-12-31", "2022-01-01"
RF = 0.04
ER = {"SSO": .0089, "UPRO": .0091, "QLD": .0095, "TQQQ": .0084, "TMF": .0105}
SPREAD = 0.005          # financing spread over T-bill on the levered portion (calibrated in validate.py)
COST_BPS = {}           # asset -> bps per side
BORROW = 0.07
SECT = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
ASSETS = ["SPY", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "IWM", "QQQ", "VNQ"]
DEFENSE = {"CASH", "IEF", "TLT", "SHY"}


def panel():
    syms = sorted(set(SECT + ASSETS + ["SHY", "DIA", "SPY", "QQQ", "TLT", "IEF", "SSO", "UPRO", "QLD", "TQQQ", "TMF"]))
    base = load("SPY").index
    O, C = {}, {}
    for s in syms:
        d = load(s)
        O[s] = d["Open"].reindex(base)
        C[s] = d["Close"].reindex(base)
    O, C = pd.DataFrame(O), pd.DataFrame(C)
    O = O.where(O.notna(), C)
    irx = load("^IRX")["Close"].reindex(base).ffill() / 100
    vix = load("^VIX")["Close"].reindex(base).ffill()
    vix3 = load("^VIX3M")["Close"].reindex(base).ffill()
    return O, C, irx, vix, vix3


def lev_ret(r, irx, L, er=0.0089, spread=SPREAD):
    return L * r - er / 252 - (L - 1) * (irx.shift(1).fillna(0) + spread) / 252


class Ctx:
    def __init__(self):
        self.O, self.C, self.irx, self.vix, self.vix3 = panel()
        O, C = self.O, self.C
        # open-to-open return earned by holding from open d to open d+1 (decided at close d-1)
        R = O.shift(-1) / O - 1
        R["CASH"] = (self.irx - 0.001) / 252
        R["BORROW"] = -BORROW / 252
        for u, tag in (("SPY", "SPY"), ("QQQ", "QQQ")):
            for L, er in ((2, .0090), (3, .0090)):
                R[f"{tag}x{L}"] = lev_ret(R[u], self.irx, L, er)
        self.R = R
        self.cost = {c: 2.0 for c in R.columns}
        for c in R.columns:
            if "x" in c or c in ("SSO", "UPRO", "QLD", "TQQQ", "TMF"):
                self.cost[c] = 3.0
        for c in ("DBC", "EEM", "VNQ"):
            self.cost[c] = 3.0
        self.cost["CASH"] = 1.0
        self.cost["BORROW"] = 0.0
        self.cc = C.pct_change()

    def sma(self, s, n):
        return self.C[s].rolling(n).mean()

    def mom(self, s, lb, skip=21):
        return self.C[s].shift(skip) / self.C[s].shift(skip + lb) - 1

    def rv(self, s, n):
        return self.cc[s].rolling(n).std() * np.sqrt(252)


def month_ends(idx):
    s = pd.Series(idx, index=idx)
    return s.groupby([idx.year, idx.month]).last().values


def week_ends(idx):
    s = pd.Series(idx, index=idx)
    iso = idx.isocalendar()
    return s.groupby([iso.year.values, iso.week.values]).last().values


def hold(sig_w, rebal_dates):
    """sig_w: DataFrame of target weights on rebal dates (at close). Forward-fill, then shift 1 (trade next open)."""
    w = sig_w.reindex(sig_w.index.union(rebal_dates)).loc[rebal_dates]
    return w


def to_W(ctx, target):
    """target: DataFrame indexed by signal date (close). Returns W indexed by holding date (decided prior close)."""
    W = target.reindex(ctx.R.index).ffill().shift(1).fillna(0.0)
    cols = [c for c in ctx.R.columns if c in W.columns]
    return W[cols]


def run(ctx, W, a=DEV0, b=None):
    b = b or ctx.R.index[-2].strftime("%Y-%m-%d")
    W = W.loc[a:b]
    R = ctx.R[W.columns].loc[a:b]
    prev = W.shift(1).fillna(0.0)
    prev.iloc[0] = 0.0
    bps = np.array([ctx.cost[c] for c in W.columns]) / 1e4
    turn = (W - prev).abs()
    cost = (turn * bps).sum(axis=1)
    ret = (W * R.fillna(0)).sum(axis=1) - cost
    return ret, turn.sum(axis=1)


def stats(ret, W=None, turn=None):
    n = len(ret)
    yrs = n / 252
    eq = (1 + ret).cumprod()
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    ex = ret - RF / 252
    sh = ex.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    out = dict(CAGR=cagr, Sharpe=sh, MaxDD=dd)
    if W is not None:
        risk = [c for c in W.columns if c not in DEFENSE and c != "BORROW"]
        out["Expo"] = (W[risk].clip(lower=0).sum(axis=1) > 1e-9).mean()
    if turn is not None:
        out["Trd/yr"] = (turn > 1e-6).sum() / yrs
        out["Turn/yr"] = turn.sum() / 2 / yrs
    return out


def boot_t(x, block=20, B=2000, seed=0):
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    st = rng.integers(0, n, size=(B, nb))
    idx = (st[:, :, None] + np.arange(block)) % n
    m = x[idx.reshape(B, -1)[:, :n]].mean(axis=1)
    return x.mean() / m.std()


def bench(ctx, sym_or_col, a, b):
    W = pd.DataFrame({sym_or_col: 1.0}, index=ctx.R.index)
    r, t = run(ctx, W, a, b)
    return r, stats(r, W, t)


def placebo(ctx, W, a, b, n=1000, seed=1):
    """Circularly shift the whole weight path within window: same exposure/turnover/holdings, destroys timing."""
    Wd = W.loc[a:b]
    R = ctx.R[W.columns].loc[a:b].fillna(0).values
    bps = np.array([ctx.cost[c] for c in W.columns]) / 1e4
    Wv = Wd.values
    N = len(Wv)
    rng = np.random.default_rng(seed)
    shs, cagrs = [], []
    for _ in range(n):
        s = int(rng.integers(21, N - 21))
        Ws = np.roll(Wv, s, axis=0)
        prev = np.vstack([np.zeros((1, Ws.shape[1])), Ws[:-1]])
        ret = (Ws * R).sum(1) - (np.abs(Ws - prev) * bps).sum(1)
        shs.append((ret.mean() - RF / 252) / ret.std() * np.sqrt(252))
        cagrs.append(np.prod(1 + ret) ** (252 / N) - 1)
    return np.array(shs), np.array(cagrs)


def mc(ret, paths=5000, years=5, block=20, start=5000.0, seed=7):
    x = np.asarray(ret, float)
    n = len(x)
    days = years * 252
    nb = int(np.ceil(days / block))
    rng = np.random.default_rng(seed)
    st = rng.integers(0, n, size=(paths, nb))
    idx = ((st[:, :, None] + np.arange(block)) % n).reshape(paths, -1)[:, :days]
    eq = start * np.cumprod(1 + x[idx], axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, start), axis=1)
    mdd = (eq / peak - 1).min(axis=1)
    return dict(P_DD50=(mdd <= -0.5).mean(), P_10x=(eq[:, -1] >= 10 * start).mean(),
                med_end=float(np.median(eq[:, -1])), P_loss=(eq[:, -1] < start).mean(),
                p10_end=float(np.percentile(eq[:, -1], 10)))
