import sys, numpy as np, pandas as pd
"""Overnight-only (close-to-open) holding vs buy-and-hold at several round-trip costs.
Run from the repo root: .venv/bin/python research/overnight.py SPY QQQ UPRO TQQQ"""
def load(sym):
    for d in ("research/data", "research/rotation/data"):
        try: return pd.read_csv(f"{d}/{sym}.csv", parse_dates=["Date"]).set_index("Date")
        except FileNotFoundError: pass
def stats(r):
    r = r.dropna()
    yrs = len(r)/252
    eq = (1+r).cumprod()
    cagr = eq.iloc[-1]**(1/yrs)-1
    ex = r - 0.04/252
    sh = ex.mean()/r.std()*np.sqrt(252)
    dd = (eq/eq.cummax()-1).min()
    # block-bootstrap-free t: 10-day block sums
    b = r.groupby(np.arange(len(r))//10).sum()
    t = b.mean()/b.std()*np.sqrt(len(b))
    return f"CAGR {cagr*100:6.1f}%  Sharpe(rf4%) {sh:5.2f}  maxDD {dd*100:6.1f}%  t(raw) {t:4.1f}"
for sym in sys.argv[1:]:
    df = load(sym)
    on = df.Open/df.Close.shift(1)-1
    intra = df.Close/df.Open-1
    bh = df.Close.pct_change()
    for name, lo, hi in (("pre-2022", None, "2021-12-31"), ("2022+", "2022-01-01", None)):
        sl = slice(lo, hi)
        print(f"{sym} {name} ({on[sl].dropna().index[0].year}-)")
        print(f"   buy&hold        {stats(bh[sl])}")
        print(f"   intraday only   {stats(intra[sl])}")
        for c in (0, 0.5, 1, 2, 4):
            print(f"   overnight {c:>3}bp {stats(on[sl]-c/1e4)}")
