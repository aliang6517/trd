"""Validate simulated leveraged ETFs vs actual (close-to-close, adjusted)."""
import numpy as np, pandas as pd
from research.rotation.lib import *
ctx = Ctx()
cc, irx = ctx.cc, ctx.irx
rows = []
for etf, u, L in [("SSO","SPY",2),("UPRO","SPY",3),("QLD","QQQ",2),("TQQQ","QQQ",3),("TMF","TLT",3)]:
    a = cc[etf].dropna().index[0] + pd.Timedelta(days=5)
    for sp in (0.0, 0.005, 0.01):
        sim = lev_ret(cc[u], irx, L, ER[etf], sp).loc[a:]
        act = cc[etf].loc[a:]
        yrs = len(act)/252
        rows.append(dict(etf=etf, spread=sp, start=a.date(), actCAGR=(1+act).prod()**(1/yrs)-1, simCAGR=(1+sim).prod()**(1/yrs)-1,
            corr=act.corr(sim), TE=(act-sim).std()*np.sqrt(252), cumratio=(1+sim).prod()/(1+act).prod()))
df = pd.DataFrame(rows)
pd.options.display.float_format = "{:.4f}".format
print(df.to_string(index=False))
df.to_csv(Path(__file__).parent/"out"/"validation.csv", index=False)
