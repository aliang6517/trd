"""Download extra symbols into research/volatility/data/ (full history)."""
from pathlib import Path
import pandas as pd, yfinance as yf
D = Path(__file__).parent / "data"; D.mkdir(exist_ok=True)
SYMS = ["^VIX9D","^VVIX","^SKEW","VXX","SVXY","UVXY","VIXY","SVIX","SSO","UPRO","SPXL","SPXU","SH","SDS","SPXS","^VIX","^VIX3M","SPY","^GSPC","^VIX6M","^VXMT"]
for s in SYMS:
    p = D / (s.replace("^","_")+".csv")
    df = yf.download(s, start="2005-01-01", auto_adjust=True, progress=False, multi_level_index=False)
    if len(df)==0: print(s,"EMPTY"); continue
    df = df[["Open","High","Low","Close"]].dropna(); df.index=pd.to_datetime(df.index).tz_localize(None)
    df.to_csv(p); print(s,len(df),df.index[0].date(),df.index[-1].date())
