"""Development-phase exploration: ONLY data < 2022-01-01. Counts variants."""
import itertools, numpy as np, pandas as pd
from lib import *
P = panel(); dev = P[P.index < SPLIT]
R = P.pct_change()
V, V3, V9 = P["^VIX"], P["^VIX3M"], P["^VIX9D"]
ratio = V / V3; r9 = V9 / V
rv = (np.log(P.SPY).diff().rolling(21).std() * np.sqrt(252) * 100)  # realized vol (pts)
res = []
def run(name, ret, sig, cost, lev=1.0, start=None):
    r, p = backtest(ret, sig, cost, 1, lev)
    m = r.index < SPLIT
    if start is not None: m &= r.index >= start
    s = stats(r[m], p[m]); res.append((name, s)); return s
# S1 short-vol carry on actual SVXY (2011-10 start). 16 variants
print("S1 SVXY carry (dev, actual SVXY incl Feb-2018)")
for thr, t9, vmax in itertools.product([0.85, 0.90, 0.95, 1.0], [None, 1.0], [None, 30]):
    sig = (ratio < thr)
    if t9: sig &= (r9 < t9)
    if vmax: sig &= (V < vmax)
    s = run(f"S1 thr={thr} r9={t9} vmax={vmax}", R.SVXY, sig.astype(float), 3, start="2011-10-06")
    print(f"thr={thr} r9={t9} vmax={vmax}", fmt(s))
sv = stats(R.SVXY[(R.index<SPLIT)&(R.index>="2011-10-06")]); print("BH SVXY", fmt({**sv,"expo":1,"tpy":0}))
spy = stats(R.SPY[(R.index<SPLIT)&(R.index>="2011-10-06")]); print("BH SPY same window", fmt({**spy,"expo":1,"tpy":0}))

# S2 equity timing on SPY (2007-2021). 8 variants (+ 4 on VRP rule)
print("\nS2 SPY timing (dev 2007-2021)")
st = "2007-01-01"
bh = stats(R.SPY[(R.index<SPLIT)&(R.index>=st)]); print("BH SPY", fmt({**bh,"expo":1,"tpy":0}))
for vmax, thr in itertools.product([20, 25, 30, 1e9], [0.95, 1.0]):
    sig = ((V < vmax) & (ratio < thr)).astype(float)
    s = run(f"S2 vmax={vmax} thr={thr}", R.SPY, sig, 2, start=st); print(f"vmax={vmax} thr={thr}", fmt(s))
# VRP rule: hold SPY when VIX^2/100^2 - realized var > 0 ... implied vol - realized vol gap in pts
vrp = V - rv
for c in [0, 3, 6, 9]:
    sig = (vrp > c).astype(float); s = run(f"S2 VRP>{c}", R.SPY, sig, 2, start=st); print(f"VRP>{c}", fmt(s))
# Predictive regression: fwd 21d SPY return on VRP (dev only)
fwd = np.log(P.SPY).diff(21).shift(-21)
d = pd.concat([vrp, V, ratio, fwd], axis=1, keys=["vrp","vix","ratio","fwd"]).dropna(); d = d[(d.index<SPLIT)]
d = d.iloc[::21]  # non-overlapping
import numpy.linalg as la
for c in ["vrp","vix","ratio"]:
    x = (d[c]-d[c].mean())/d[c].std(); b = np.polyfit(x, d.fwd, 1); print(c, "beta per 1sd", round(b[0]*100,2), "% /21d; corr", round(np.corrcoef(x,d.fwd)[0,1],3), "n", len(d))

# S3 spike mean-reversion: buy SPY after VIX jump. 9 variants
print("\nS3 VIX spike -> long SPY (dev 2007-2021)")
for N, k in itertools.product([15, 25, 40], [3, 5, 10]):
    jump = (V.pct_change(1) * 100 > N) & (ratio > 1.0)
    # hold k days after signal
    sig = jump.astype(float).rolling(k, min_periods=1).max()
    s = run(f"S3 N={N} k={k}", R.SPY, sig, 2, start=st); print(f"N={N} k={k} events={int(jump.sum())}", fmt(s))
# S4 long vol on VIXY (2011+). 6 variants
print("\nS4 long VIXY timing (dev)")
vv = P["^VVIX"]
for name, cond in {
 "backwd&r9>1": (ratio > 1) & (r9 > 1),
 "backwd": ratio > 1,
 "r9>1.05": r9 > 1.05,
 "VVIX/VIX>7.5&VIX>20": (vv / V > 6) & (V > 20) ,
 "VIX jump>15%": V.pct_change() * 100 > 15,
 "ratio>0.95&vix up": (ratio > 0.95) & (V.diff(3) > 2)}.items():
    s = run(f"S4 {name}", R.VIXY, cond.astype(float), 3, start="2011-10-06"); print(name, fmt(s))
bh = stats(R.VIXY[(R.index<SPLIT)&(R.index>="2011-10-06")]); print("BH VIXY", fmt({**bh,"expo":1,"tpy":0}))
print("\nTOTAL variants run:", len(res))
