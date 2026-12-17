"""Stage 4: frozen candidates through sealed holdout (2022-01-01 -> latest) + benchmarks, leverage, MC, importance stability.
Prints markdown tables to out/holdout_tables.md"""
import sys, io
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from features import build
from bt import *
OUT = Path(__file__).parent / "out"
_, _, close = build()
ret, cost = mats(None, close)
LO, HI = pd.Timestamp("2011-01-01"), pd.Timestamp("2100-01-01")

# Frozen BEFORE looking at 2022+: selected by max pre-2022 NW alpha-t among 64 configs (A),
# and among configs with pre-2022 exposure >= 15% (B).
sel = pd.read_csv(OUT / "select_pre2022.csv")
A = sel.iloc[0]
B = sel[sel.Expo > 0.15].iloc[0]
cands = {"A (max alpha-t, all 64)": A, "B (max alpha-t, expo>15%)": B}
md = io.StringIO()
def w(s=""): md.write(s + "\n")
def tbl(df, fmt=3):
    w(df.round(fmt).to_markdown()); w()

def cfg_str(c): return f"{c.model}/{c.target}/{c.scope}/thr={c.thr}/{c.univ}"
w("## Frozen candidates (chosen on 2011-2021 only)")
for n, c in cands.items(): w(f"- {n}: {cfg_str(c)}  (pre-2022 alpha-t {c.alpha_t_nw:.2f}, expo {c.Expo:.2f}, Sharpe {c.Sharpe:.2f})")
w()

def pr_of(c): return pivot_pred(pd.read_pickle(OUT / f"preds_{c.model}_{c.target}_{c.scope}.pkl"))
res, series = {}, {}
rows = []
LEV = {}
for n, c in cands.items():
    P = pr_of(c)
    for per, lo, hi in (("pre2022", LO, CUT), ("holdout", CUT, HI)):
        o, sr, ex, bw = evaluate(P, ret, cost, c.thr, c.univ, lo, hi)
        o["t_boot_sr"] = block_boot_t((sr - RF / 252).values)
        o["t_boot_alpha"] = block_boot_t(ex.values)
        rows.append(dict(cand=n.split()[0], period=per, **o))
        if per == "holdout": series[n] = (sr, ex, bw)
r = pd.DataFrame(rows)
w("## Candidates: pre-2022 vs sealed holdout (net of costs; t = block-bootstrap, block=10d)")
w("`alpha` = return over exposure-matched mix of benchmark and 4% cash. `t_boot_sr` = t of excess-over-cash mean.")
tbl(r.set_index(["cand", "period"])[["CAGR", "Sharpe", "MaxDD", "Expo", "Trd_yr", "alpha_ann", "alpha_t_nw", "t_boot_alpha", "t_boot_sr", "N"]])

# benchmarks over holdout
idx = series[list(series)[0]][0].index
spy = ret["SPY"].reindex(idx)
ew = ret.reindex(idx).mean(axis=1)
cash = pd.Series(RF / 252, index=idx)
bm = pd.DataFrame({"SPY buy&hold": perf(spy, 1.0, 0), "EW 10-ETF buy&hold": perf(ew, 1.0, 0), "4% cash": perf(cash, 0.0, 0)}).T
for sym in ("QQQ", "GLD", "TLT"):
    bm.loc[f"{sym} buy&hold"] = pd.Series(perf(ret[sym].reindex(idx), 1.0, 0))
w("## Benchmarks over holdout window (%s -> %s)" % (idx[0].date(), idx[-1].date()))
tbl(bm[["CAGR", "Sharpe", "MaxDD", "Expo", "N"]])

# leverage + MC
def lev(r, k, e=None):
    """Scale RISKY exposure by k; unused cash stays in cash at 4%; borrow (7%/yr) only on the part of k*exposure above 100%."""
    if k == 1: return r
    e = pd.Series(1.0, index=r.index) if e is None else e.reindex(r.index).fillna(0)
    ke = k * e
    return k * (r - (1 - e) * RF / 252) + (1 - ke).clip(lower=0) * RF / 252 - (ke - 1).clip(lower=0) * 0.07 / 252
def mc(r, k, e=None, paths=5000, years=5, block=20, seed=1, start=5000.0):
    x = lev(r, k, e).values; n = len(x); T = years * 252; nb = int(np.ceil(T / block))
    rng = np.random.default_rng(seed)
    st = rng.integers(0, n - block + 1, size=(paths, nb))
    ix = (st[:, :, None] + np.arange(block)).reshape(paths, -1)[:, :T]
    eq = start * np.cumprod(1 + np.clip(x[ix], -0.99, None), axis=1)
    eq = np.concatenate([np.full((paths, 1), start), eq], axis=1)
    dd = (eq / np.maximum.accumulate(eq, axis=1) - 1).min(axis=1)
    return (dd <= -0.5).mean(), (eq[:, -1] >= 10 * start).mean(), np.median(eq[:, -1])
lr_rows = []
for n, (sr, ex, bw) in list(series.items()) + [("SPY buy&hold", (spy.dropna(), None, None))]:
    ee = None if bw is None else bw.sum(axis=1)
    for k in ((1, 2, 3, 10) if bw is not None else (1, 2, 3)):
        rr = lev(sr, k, ee); p = perf(rr)
        p50, p10, med = mc(sr, k, ee)
        lr_rows.append(dict(strategy=n.split()[0] if n != "SPY buy&hold" else n, lev=k, CAGR=p["CAGR"], Sharpe=p["Sharpe"], MaxDD=p["MaxDD"],
                            P_dd50=p50, P_10x=p10, median_end_usd=med))
w("## Leverage view on holdout returns (risky exposure x k, cash stays 4%, borrow 7%/yr only above 100% exposure; k=10 is informational/post-hoc) and 5-yr block-bootstrap MC from $5k (5,000 paths, block 20d, resampled from holdout days)")
tbl(pd.DataFrame(lr_rows).set_index(["strategy", "lev"]), 3)

# yearly IC/AUC for the models behind A and B
for n, c in cands.items():
    y = pd.read_csv(OUT / f"yearly_{c.model}_{c.target}_{c.scope}.csv", index_col=0)
    w(f"## OOS yearly metrics: {c.model}/{c.target}/{c.scope}  (candidate {n.split()[0]})")
    tbl(y)
    w(f"mean within-symbol AUC pre-2022: {y.loc[:2021,'auc_sym'].mean():.4f}, holdout: {y.loc[2022:,'auc_sym'].mean():.4f}; "
      f"years with AUC_sym>0.5: {(y.auc_sym>0.5).sum()}/{len(y)}"); w()

# all 16 set summary
rows = []
for k in ("linear", "lgbm"):
    for t in ("sign1", "sign5", "mag1", "mag5"):
        for s in ("pooled", "persym"):
            y = pd.read_csv(OUT / f"yearly_{k}_{t}_{s}.csv", index_col=0)
            d = dict(model=k, target=t, scope=s, IC_sym_pre=y.loc[:2021, "ic_sym"].mean(), IC_sym_hold=y.loc[2022:, "ic_sym"].mean(),
                     IC_pool_pre=y.loc[:2021, "ic_pooled"].mean(), IC_pool_hold=y.loc[2022:, "ic_pooled"].mean(),
                     pos_years=f"{(y.ic_sym>0).sum()}/{len(y)}")
            if "auc_sym" in y: d.update(AUC_sym_pre=y.loc[:2021, "auc_sym"].mean(), AUC_sym_hold=y.loc[2022:, "auc_sym"].mean())
            rows.append(d)
w("## All 16 walk-forward prediction sets: mean OOS IC / AUC (within-symbol = time-series skill; pooled mixes in cross-sectional)")
tbl(pd.DataFrame(rows).set_index(["model", "target", "scope"]), 4)

# feature importance stability
w("## Feature-importance stability (pooled models, per-year refits)")
for k, t in (("lgbm", "sign1"), ("lgbm", "sign5"), ("lgbm", "mag5"), ("linear", "sign5")):
    imp = pd.DataFrame(pd.read_pickle(OUT / f"imp_{k}_{t}_pooled.pkl"))
    a = imp.abs()
    cors = [a.iloc[:, i].corr(a.iloc[:, i + 1], method="spearman") for i in range(a.shape[1] - 1)]
    top5 = pd.Series([frozenset(a[c].nlargest(5).index) for c in a.columns])
    freq = pd.Series([f for s in top5 for f in s]).value_counts().head(6)
    jac = np.mean([len(top5.iloc[i] & top5.iloc[i + 1]) / len(top5.iloc[i] | top5.iloc[i + 1]) for i in range(len(top5) - 1)])
    sign_stab = ""
    if k == "linear":
        ss = (np.sign(imp).mean(axis=1).abs() > 0.8).mean(); sign_stab = f", share of coefs with same sign in >=80% of years {ss:.2f}"
    w(f"- {k}/{t}: mean consecutive-year Spearman of |importance| = {np.mean(cors):.2f}; mean top-5 Jaccard = {jac:.2f}{sign_stab}; most frequent top-5: " +
      ", ".join(f"{i}({v}/{a.shape[1]})" for i, v in freq.items()))
w()

import glob
fs = [f for f in glob.glob(str(OUT / "placebo_*.csv")) if "-1_0" not in f]
if fs:
    pl = pd.concat([pd.read_csv(f) for f in fs]); real = pd.read_csv(OUT / "placebo_-1_0.csv")
    pl[["pre_t", "h_t", "h_sharpe"]] = pl[["pre_t", "h_t", "h_sharpe"]].fillna(0)
    real[["pre_t", "h_t", "h_sharpe"]] = real[["pre_t", "h_t", "h_sharpe"]].fillna(0)
    nrun = pl.seed.nunique()
    w(f"## Shuffled-label placebo ({nrun} runs; every training set label-permuted, full walk-forward, all 64 configs)")
    key = ["model", "target", "scope", "thr", "univ"]
    def pct(x, dist): return (np.asarray(dist) < x).mean() + 0.5 * (np.asarray(dist) == x).mean()
    out = []
    for n, c in cands.items():
        m = np.ones(len(pl), bool); mr = np.ones(len(real), bool)
        for k_ in key: m &= (pl[k_] == c[k_]).values; mr &= (real[k_] == c[k_]).values
        g, rr = pl[m], real[mr].iloc[0]
        out.append(dict(cand=n.split()[0], test="same config, placebo vs real", real_pre_t=rr.pre_t, pctl_pre_t=pct(rr.pre_t, g.pre_t),
                        real_hold_t=rr.h_t, pctl_hold_t=pct(rr.h_t, g.h_t), real_hold_sharpe=rr.h_sharpe, pctl_hold_sharpe=pct(rr.h_sharpe, g.h_sharpe),
                        placebo_hold_sharpe_p95=g.h_sharpe.quantile(.95)))
    for n, minexpo in (("A", -1), ("B", 0.15)):
        sel_p = []
        for sd, g in pl.groupby("seed"):
            g = g[g.pre_expo > minexpo]
            sel_p.append(g.loc[g.pre_t.idxmax()])
        sel_p = pd.DataFrame(sel_p)
        rg = real[real.pre_expo > minexpo]; rr = rg.loc[rg.pre_t.idxmax()]
        out.append(dict(cand=n, test="selection-aware (best of 64 by pre-2022 t, per run)", real_pre_t=rr.pre_t, pctl_pre_t=pct(rr.pre_t, sel_p.pre_t),
                        real_hold_t=rr.h_t, pctl_hold_t=pct(rr.h_t, sel_p.h_t), real_hold_sharpe=rr.h_sharpe, pctl_hold_sharpe=pct(rr.h_sharpe, sel_p.h_sharpe),
                        placebo_hold_sharpe_p95=sel_p.h_sharpe.quantile(.95)))
    tbl(pd.DataFrame(out).set_index(["cand", "test"]), 3)
    w("Placebo distribution of the pre-2022 max alpha-t (best of 64): mean %.2f, p95 %.2f, max %.2f; real = %.2f" % (
        pl.groupby("seed").pre_t.max().mean(), pl.groupby("seed").pre_t.max().quantile(.95), pl.groupby("seed").pre_t.max().max(), real.pre_t.max()))
    w("Placebo mean holdout exposure of same-config A: %.3f vs real %.3f" % (pl[(pl.model==cands['A (max alpha-t, all 64)'].model)&(pl.target==cands['A (max alpha-t, all 64)'].target)&(pl.scope==cands['A (max alpha-t, all 64)'].scope)&(pl.thr==cands['A (max alpha-t, all 64)'].thr)&(pl.univ==cands['A (max alpha-t, all 64)'].univ)].h_expo.mean(), real[(real.model=='lgbm')&(real.target=='sign1')&(real.scope=='pooled')&(real.thr==0.55)&(real.univ=='panel')].h_expo.iloc[0]))
    w()
(OUT / "holdout_tables.md").write_text(md.getvalue())
print(md.getvalue())
