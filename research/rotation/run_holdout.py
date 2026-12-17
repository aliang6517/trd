"""Stage 2: evaluate chosen rules ONCE on holdout (2022-01-01..latest) + leverage view + MC. Writes out/*.csv and tables."""
import json
import numpy as np, pandas as pd
from research.rotation.lib import *
from research.rotation.strategies import registry, timing
OUT = Path(__file__).parent / "out"
ctx = Ctx()
V = registry(ctx)
ch = json.load(open(OUT / "chosen.json"))
END = ctx.R.index[-2].strftime("%Y-%m-%d")
spy_h, _ = bench(ctx, "SPY", HOLD0, END)
rows = []
for tag, name in ch["chosen"].items():
    W = V[name][1]()
    rd, td = run(ctx, W, DEV0, DEV1); sd = stats(rd, W.loc[DEV0:DEV1], td)
    rh, th = run(ctx, W, HOLD0, END); sh = stats(rh, W.loc[HOLD0:END], th)
    plS, plC = placebo(ctx, W, HOLD0, END)
    sd_ = {f"dev_{k}": v for k, v in sd.items() if k in ("CAGR", "Sharpe", "MaxDD")}
    rows.append(dict(tag=tag, rule=name, **sd_, **{f"h_{k}": v for k, v in sh.items()},
        h_t_rf=boot_t(rh - RF / 252), h_t_vsSPY=boot_t(rh - spy_h.reindex(rh.index)),
        plc_pct_Sharpe=(plS < sh["Sharpe"]).mean() * 100, plc_pct_CAGR=(plC < sh["CAGR"]).mean() * 100,
        plc_med_Sharpe=np.median(plS)))
H = pd.DataFrame(rows)
H.to_csv(OUT / "holdout_chosen.csv", index=False)
pd.options.display.float_format = "{:.3f}".format; pd.options.display.width = 250
print(H.T.to_string())

# benchmarks
brow = []
for lab, col in [("SPY", "SPY"), ("QQQ", "QQQ"), ("SPYx2 sim", "SPYx2"), ("SPYx3 sim", "SPYx3"), ("QQQx3 sim", "QQQx3"), ("IEF", "IEF"), ("TLT", "TLT")]:
    for per, (a, b) in {"dev": (DEV0, DEV1), "hold": (HOLD0, END)}.items():
        r, s = bench(ctx, col, a, b); brow.append(dict(bench=lab, per=per, **s))
for per, (a, b) in {"dev": (DEV0, DEV1), "hold": (HOLD0, END)}.items():
    n = len(ctx.R.loc[a:b]); brow.append(dict(bench="cash4%", per=per, CAGR=0.04, Sharpe=0, MaxDD=0))
B = pd.DataFrame(brow); B.to_csv(OUT / "benchmarks.csv", index=False); print(B.to_string())

# leverage view for the chosen D rule (SPY sma100/IEF) and canonical sma200/CASH
lv = []; series = {}
for lab, (rule, off) in {"sma100/IEF": ("sma100", "IEF"), "sma200/CASH": ("sma200", "CASH")}.items():
    for L in (1, 2, 3):
        col = "SPY" if L == 1 else f"SPYx{L}"
        W = timing(ctx, col, "SPY", rule, off)
        for per, (a, b) in {"dev": (DEV0, DEV1), "hold": (HOLD0, END), "full": (DEV0, END)}.items():
            r, t = run(ctx, W, a, b); s = stats(r, W.loc[a:b], t)
            lv.append(dict(rule=lab, L=L, per=per, **s))
            if per == "full": series[f"{lab} {L}x"] = r
for L in (1, 2, 3):
    col = "SPY" if L == 1 else f"SPYx{L}"
    r, _ = bench(ctx, col, DEV0, END); series[f"B&H {L}x"] = r
LV = pd.DataFrame(lv); LV.to_csv(OUT / "leverage.csv", index=False); print(LV.to_string())

mcr = []
for k, r in series.items():
    m = mc(r.values); mcr.append(dict(strategy=k, **m))
M = pd.DataFrame(mcr); M.to_csv(OUT / "mc.csv", index=False); print(M.to_string())

# MC from holdout-only returns too (regime sensitivity)
mh = []
for lab, (rule, off) in {"sma100/IEF": ("sma100", "IEF")}.items():
    for L in (1, 2, 3):
        col = "SPY" if L == 1 else f"SPYx{L}"
        W = timing(ctx, col, "SPY", rule, off)
        r, _ = run(ctx, W, DEV0, DEV1)
        mh.append(dict(strategy=f"{lab} {L}x DEV-only bootstrap", **mc(r.values)))
        r, _ = run(ctx, W, HOLD0, END)
        mh.append(dict(strategy=f"{lab} {L}x HOLD-only bootstrap", **mc(r.values)))
MH = pd.DataFrame(mh); MH.to_csv(OUT / "mc_split.csv", index=False); print(MH.to_string())

# real-ETF check (UPRO/SSO real vs sim, from UPRO inception) for sma100/IEF
chk = []
for real, sim in (("UPRO", "SPYx3"), ("SSO", "SPYx2")):
    a = str(ctx.R[real].dropna().index[0].date()) if real == "SSO" else "2009-09-01"
    a = max(a, "2008-01-01") if real == "UPRO" else "2008-01-01"
    for lab, col in (("real", real), ("sim", sim)):
        W = timing(ctx, col, "SPY", "sma100", "IEF")
        for per, (x, y) in {"dev": (max(a, DEV0), DEV1), "hold": (HOLD0, END)}.items():
            r, t = run(ctx, W, x, y); chk.append(dict(etf=real, kind=lab, per=per, **stats(r, W.loc[x:y], t)))
CK = pd.DataFrame(chk); CK.to_csv(OUT / "real_vs_sim.csv", index=False); print(CK.to_string())
