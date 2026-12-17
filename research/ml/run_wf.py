"""Stage 1: all walk-forward prediction sets (16) -> out/preds_*.pkl and yearly metrics."""
import sys, itertools, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from features import build
from wf import walk_forward, yearly_metrics
OUT = Path(__file__).parent / "out"
panel, feats, close = build()
panel.to_pickle(OUT / "panel.pkl")
sets = [(k, t, s) for k in ("linear", "lgbm") for t in ("sign1", "sign5", "mag1", "mag5") for s in ("pooled", "persym")]
for k, t, s in sets:
    f = OUT / f"preds_{k}_{t}_{s}.pkl"
    if f.exists():
        continue
    t0 = time.time()
    pr, imp = walk_forward(panel, feats, k, t, s, want_imp=(s == "pooled"))
    pr.to_pickle(f)
    pd.to_pickle(imp, OUT / f"imp_{k}_{t}_{s}.pkl")
    m = yearly_metrics(pr, t)
    m.to_csv(OUT / f"yearly_{k}_{t}_{s}.csv")
    print(k, t, s, f"{time.time()-t0:.0f}s", "IC_sym pre22 %.4f hold %.4f" % (m.loc[:2021, "ic_sym"].mean(), m.loc[2022:, "ic_sym"].mean()), flush=True)
