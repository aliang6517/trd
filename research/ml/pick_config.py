"""Stage 2: evaluate 8 sign sets x 3 thresholds x 2 universes (48 configs) on PRE-2022 only."""
import sys, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from bt import *
OUT = Path(__file__).parent / "out"
panel = pd.read_pickle(OUT / "panel.pkl")
from features import build
_, _, close = build()
ret, cost = mats(None, close)
rows = []
for (k, t, s) in SIGN_SETS:
    P = pivot_pred(pd.read_pickle(OUT / f"preds_{k}_{t}_{s}.pkl"))
    for thr in THRS:
        for u in ("panel", "spy"):
            o, *_ = evaluate(P, ret, cost, thr, u, pd.Timestamp("2011-01-01"), CUT)
            rows.append(dict(model=k, target=t, scope=s, thr=thr, univ=u, **o))
df = pd.DataFrame(rows).sort_values("alpha_t_nw", ascending=False)
df.to_csv(OUT / "select_pre2022.csv", index=False)
pd.set_option("display.width", 250)
print(len(df), "configs")
print(df.head(12).round(3).to_string())
print(df.alpha_t_nw.describe())
