"""Stage 3: shuffled-label placebo. usage: placebo.py START END  (seeds). Seed -1 = real labels.
For every run, retrain all 8 sign sets on permuted training labels, evaluate all 64 configs
pre-2022 (selection window) and holdout (2022+)."""
import sys, os
os.environ.setdefault("ML_NJOBS", "1")
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from features import build
from wf import walk_forward
from bt import *
OUT = Path(__file__).parent / "out"
panel = pd.read_pickle(OUT / "panel.pkl")
feats = [c for c in panel.columns if c not in ("y1", "y5", "sym", "date")]
_, _, close = build()
ret, cost = mats(None, close)
LO = pd.Timestamp("2011-01-01")
HI = pd.Timestamp("2100-01-01")


def one_run(seed):
    rows = []
    for (k, t, s) in SIGN_SETS:
        if seed < 0:
            pr = pd.read_pickle(OUT / f"preds_{k}_{t}_{s}.pkl")
        else:
            pr, _ = walk_forward(panel, feats, k, t, s, shuffle_seed=seed * 100 + sum(map(ord, k + t + s)) % 97)
        P = pivot_pred(pr)
        for thr in THRS:
            for u in ("panel", "spy"):
                a, *_ = evaluate(P, ret, cost, thr, u, LO, CUT)
                h, *_ = evaluate(P, ret, cost, thr, u, CUT, HI)
                rows.append(dict(seed=seed, model=k, target=t, scope=s, thr=thr, univ=u,
                                 pre_t=a["alpha_t_nw"], pre_sharpe=a["Sharpe"], pre_expo=a["Expo"], pre_cagr=a["CAGR"],
                                 h_t=h["alpha_t_nw"], h_sharpe=h["Sharpe"], h_expo=h["Expo"], h_cagr=h["CAGR"], h_alpha=h["alpha_ann"]))
    return rows


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    allrows = []
    for sd in range(a, b):
        allrows += one_run(sd)
        pd.DataFrame(allrows).to_csv(OUT / f"placebo_{a}_{b}.csv", index=False)
        print("done seed", sd, flush=True)
