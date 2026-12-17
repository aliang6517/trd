"""Calendar/overnight research engine. Run from repo root: .venv/bin/python research/calendar_effects/run.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))          # NOT research/ (would shadow stdlib calendar)
from research import data as D

HERE = Path(__file__).parent
RF = 0.04; RFD = RF / 252
W_ON, W_ID = 0.7, 0.3                   # time weights of overnight / intraday legs (for exposure and cash accrual)
SPLIT = pd.Timestamp("2022-01-01")
FOMC = pd.read_csv(HERE / "fomc_dates.csv", parse_dates=["date"])["date"]


class Inst:
    def __init__(self, sym, extra_bps=0.0, lev_etf=False):
        df = D.load(sym)
        self.sym = sym; self.df = df; self.dates = df.index; n = len(df); self.n = n
        o, c = df["Open"].values, df["Close"].values
        r_on = np.r_[0.0, o[1:] / c[:-1] - 1]; r_id = c / o - 1
        self.r = np.empty(2 * n); self.r[0::2] = r_on; self.r[1::2] = r_id
        self.r[0] = 0
        # per-side cost (fraction): max(2bp (3bp lev), 1c/price) + extra
        base = 3.0 if lev_etf else 2.0
        px = np.empty(2 * n); px[0::2] = o; px[1::2] = c
        # price used is split/div-adjusted => understates historical price => conservative on the 1c floor
        self.cost = (np.maximum(base, 1e4 * 0.01 / px) + extra_bps) / 1e4
        self.day_of_leg = np.repeat(np.arange(n), 2)
        self.wexp = np.tile([W_ON, W_ID], n)
        self.is_dev_day = self.dates < SPLIT
        self.split_idx = int(self.is_dev_day.sum())

    # ---- evaluate a leg-position vector p (0/1 or leverage-scaled externally)
    def daily(self, p, lev=1.0, borrow=0.07, cost_mult=1.0):
        dp = np.abs(np.diff(p, prepend=0.0))
        net = lev * p * self.r - lev * dp * self.cost * cost_mult - (lev - 1) * borrow / 252 * p * self.wexp
        cash = RFD * self.wexp * (1 - p)
        tot = net + cash
        d = tot.reshape(-1, 2).sum(1)
        entries = ((np.diff(p, prepend=0.0)) > 0).reshape(-1, 2).sum(1)
        expo = (p * self.wexp).reshape(-1, 2).sum(1)
        return d, entries, expo


def nw_t(x, lags=10):
    x = np.asarray(x, float); n = len(x); m = x.mean(); e = x - m
    v = e @ e / n
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return m / np.sqrt(v / n) if v > 0 else 0.0


def metrics(d, entries, expo, dates, label=""):
    d = np.asarray(d); n = len(d)
    eq = np.cumprod(1 + d); yrs = n / 252
    cagr = eq[-1] ** (1 / yrs) - 1
    ex = d - RFD
    sh = ex.mean() / ex.std(ddof=1) * np.sqrt(252) if ex.std() > 0 else 0
    mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    return dict(CAGR=cagr, Sharpe=sh, MaxDD=mdd, Expo=expo.mean(), Trd_yr=entries.sum() / yrs,
                t=nw_t(ex), exAnn=ex.mean() * 252)


# ------------------------------------------------------------ rule masks
def win(m, i, j):  # hold from close of day i to close of day j
    if i < 0 or j >= len(m) // 2 or j <= i: return
    m[2 * (i + 1): 2 * j + 2] = 1


def on(m, t):  # overnight leg into day t (close t-1 -> open t)
    if 1 <= t < len(m) // 2: m[2 * t] = 1


def build_rules(I, vix):
    n = I.n; dates = I.dates
    cc = np.r_[np.nan, I.df["Close"].values[1:] / I.df["Close"].values[:-1] - 1]
    idr = I.r[1::2]
    v = vix.reindex(dates).ffill().values
    ym = dates.year * 100 + dates.month
    months = pd.Series(np.arange(n)).groupby(ym).apply(list).tolist()
    R = {}
    def new(): return np.zeros(2 * n)
    def mk(name, f):
        m = new(); f(m); R[name] = m
    # --- overnight
    mk("ON_all", lambda m: m.__setitem__(slice(0, None, 2), 1))
    mk("ID_all", lambda m: m.__setitem__(slice(1, None, 2), 1))
    mk("ON_after_down_day", lambda m: [on(m, t) for t in range(1, n) if cc[t - 1] < 0])
    mk("ON_after_down_intraday", lambda m: [on(m, t) for t in range(1, n) if idr[t - 1] < 0])
    mk("ON_after_VIX>20", lambda m: [on(m, t) for t in range(1, n) if v[t - 1] > 20])
    mk("ON_after_VIX>25", lambda m: [on(m, t) for t in range(1, n) if v[t - 1] > 25])
    mk("ON_down&VIX>20", lambda m: [on(m, t) for t in range(1, n) if cc[t - 1] < 0 and v[t - 1] > 20])
    mk("ON_after_down<-1%", lambda m: [on(m, t) for t in range(1, n) if cc[t - 1] < -0.01])
    # --- turn of month
    def tom(back, fwd):
        def f(m):
            for k in range(len(months) - 1):
                a, b = months[k], months[k + 1]
                if len(a) < back + 1 or len(b) < fwd: continue
                win(m, a[-back - 1], b[fwd - 1])
        return f
    mk("TOM_last2+first3", tom(2, 3)); mk("TOM_last1+first3", tom(1, 3)); mk("TOM_first3", tom(0, 3) if False else (lambda m: [win(m, months[k][-1], months[k + 1][2]) for k in range(len(months) - 1) if len(months[k + 1]) > 2]))
    # --- holidays / DOW
    wd = dates.dayofweek.values
    nxt_gap = np.r_[np.diff(dates.values).astype("timedelta64[D]").astype(int), 1]
    pre_h = [t for t in range(n - 1) if (nxt_gap[t] > 1 and wd[t] != 4) or (wd[t] == 4 and nxt_gap[t] > 3)]
    mk("PreHoliday_day", lambda m: [win(m, t - 1, t) for t in pre_h])
    mk("PreHoliday_overnight", lambda m: [on(m, t + 1) for t in pre_h])
    mk("Mon_c2c", lambda m: [win(m, t - 1, t) for t in range(1, n) if wd[t] == 0])
    mk("Fri_c2c", lambda m: [win(m, t - 1, t) for t in range(1, n) if wd[t] == 4])
    mk("Weekend_overnight", lambda m: [on(m, t) for t in range(1, n) if wd[t] == 0])
    mk("Tue-Thu_ON_only_not_weekend", lambda m: [on(m, t) for t in range(1, n) if wd[t] in (1, 2, 3, 4) and nxt_gap[t - 1] == 1])
    # --- FOMC (scheduled meetings; announcement 2pm ET on date t)
    fi = [dates.get_loc(d) for d in FOMC if d in dates]
    mk("FOMC_overnight", lambda m: [on(m, t) for t in fi])
    mk("FOMC_pre_c2c(t-1->t)", lambda m: [win(m, t - 1, t) for t in fi])
    mk("FOMC_2day(t-2->t)", lambda m: [win(m, t - 2, t) for t in fi])
    # --- NFP (approx: first Friday of month; BLS occasionally shifts => noisy)
    nfp = []
    for mm in months:
        for t in mm:
            if wd[t] == 4: nfp.append(t); break
    mk("NFP_overnight(approx)", lambda m: [on(m, t) for t in nfp])
    mk("NFP_c2c(approx)", lambda m: [win(m, t - 1, t) for t in nfp])
    # --- opex: third Friday (or last trading day <= it)
    opx = []
    for mm in months:
        fr = [t for t in mm if wd[t] == 4]
        if len(fr) >= 3: opx.append(fr[2])
        elif len(fr) == 2 and wd[mm[0]] != 4:  # unusual
            pass
    def opex_week(m):
        for t in opx:
            s = t
            while s - 1 >= 0 and wd[s - 1] < wd[s] and (dates[s] - dates[s - 1]).days <= 3 and wd[s] > 0: s -= 1
            win(m, s - 1, t)
    mk("Opex_week_c2c", opex_week)
    mk("Opex_day_c2c", lambda m: [win(m, t - 1, t) for t in opx])
    nxt_week = []
    def week_after(m):
        for t in opx:
            if t + 5 < n: win(m, t, t + 5)
    mk("Week_after_opex(c2c)", week_after)
    # --- quarter-end
    def qend(m):
        for k, mm in enumerate(months):
            if dates[mm[0]].month in (3, 6, 9, 12) and len(mm) > 4: win(m, mm[-4], mm[-1])
    mk("QuarterEnd_last3", qend)
    # --- combos (economically motivated: 'event premium days' basket; ON after stress)
    ev = np.maximum.reduce([R["TOM_last2+first3"], R["FOMC_pre_c2c(t-1->t)"], R["PreHoliday_day"]])
    R["COMBO_TOM|FOMC|PreHol"] = ev
    R["COMBO_TOM|FOMC|PreHol|ON_down&VIX>20"] = np.maximum(ev, R["ON_down&VIX>20"])
    R["BASKET_announce_overnight"] = np.maximum.reduce([R["FOMC_overnight"], R["NFP_overnight(approx)"], R["PreHoliday_overnight"]])
    return R


def runs_of(p):
    """(start, length) of runs of ones."""
    d = np.diff(np.r_[0, (p > 0).astype(int), 0])
    s = np.where(d == 1)[0]; e = np.where(d == -1)[0]
    return list(zip(s, e - s))


def placebo(I, p, lo, hi, rng, ndraw=1000, stat=lambda d, ex: np.mean(d - RFD)):
    """Random placement of the same run structure (same run lengths, start parity=even) within legs [lo,hi)."""
    rs = runs_of(p[lo:hi]); cnt = len(rs)
    out = np.empty(ndraw)
    nlegs = hi - lo
    for k in range(ndraw):
        q = np.zeros(2 * I.n)
        for (s, L) in rs:
            st = lo + 2 * rng.integers(0, max(1, (nlegs - L) // 2))
            q[st: st + L] = 1
        d, en, ex = I.daily(q)
        s_, e_ = lo // 2, hi // 2
        out[k] = np.mean(d[s_:e_] - RFD)
    return out
