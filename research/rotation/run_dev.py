"""Stage 1: DEV ONLY (2008-01-01..2021-12-31). Evaluates all variants, picks one per family, writes out/chosen.json."""
import json
import numpy as np, pandas as pd
from research.rotation.lib import *
from research.rotation.strategies import registry
OUT = Path(__file__).parent / "out"
ctx = Ctx()
V = registry(ctx)
rows = []
for name, (fam, f) in V.items():
    W = f()
    r, t = run(ctx, W, DEV0, DEV1)
    s = stats(r, W.loc[DEV0:DEV1], t)
    s.update(name=name, fam=fam, t_rf=boot_t(r - RF / 252))
    rows.append(s)
df = pd.DataFrame(rows).set_index("name")
spy, ss = bench(ctx, "SPY", DEV0, DEV1)
print("SPY dev", ss, "nvariants", len(df))
df["t_rf"] = df["t_rf"]
df.to_csv(OUT / "dev_all.csv")
pd.options.display.float_format = "{:.3f}".format
pd.options.display.width = 200
for fam, g in df.groupby("fam"):
    print(f"\n== {fam}: n={len(g)} median Sharpe {g.Sharpe.median():.2f} frac>SPY {(g.Sharpe>ss['Sharpe']).mean():.2f}")
    print(g.sort_values("Sharpe", ascending=False).head(4)[["CAGR", "Sharpe", "MaxDD", "Expo", "Trd/yr", "t_rf"]])
chosen = {fam: g.Sharpe.idxmax() for fam, g in df.groupby("fam")}
chosen["A_canon"] = "A|SPY|sma200|CASH"
chosen["D_canon"] = "D|SPYx3|sma200|CASH"
json.dump(dict(chosen=chosen, n_variants=len(df)), open(OUT / "chosen.json", "w"), indent=1)
print(chosen)
