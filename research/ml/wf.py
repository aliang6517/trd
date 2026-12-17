"""Strict walk-forward: expanding window, yearly retrain, 5-day purge+embargo."""
import os, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
warnings.filterwarnings("ignore")

PURGE = 5
FIRST_TEST_YEAR = 2011
SEED = 7


def make_model(kind: str, task: str, scope: str, seed: int = SEED):
    if kind == "linear":
        return LogisticRegression(C=0.02, max_iter=300) if task == "clf" else Ridge(alpha=3000.0 if scope == "pooled" else 300.0)
    mcs = 300 if scope == "pooled" else 40
    kw = dict(n_estimators=150, learning_rate=0.02, num_leaves=4, max_depth=3, min_child_samples=mcs,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=50.0,
              n_jobs=int(os.environ.get('ML_NJOBS', 2)), random_state=seed, verbose=-1)
    return lgb.LGBMClassifier(**kw) if task == "clf" else lgb.LGBMRegressor(**kw)


def target_arr(df, tgt):
    h = "y1" if tgt.endswith("1") else "y5"
    y = df[h].values
    if tgt.startswith("sign"):
        return (y > 0).astype(int), y
    sd = np.nanstd(y)
    return np.clip(y, -3 * sd, 3 * sd), y


def fit_predict(tr, te, feats, kind, tgt, scope, shuffle_rng=None, want_imp=False):
    task = "clf" if tgt.startswith("sign") else "reg"
    out = np.full(len(te), np.nan)
    imps = {}
    groups = [(None, tr, te)] if scope == "pooled" else [(s, tr[tr.sym == s], te[te.sym == s]) for s in sorted(tr.sym.unique())]
    for s, a, b in groups:
        a = a.dropna(subset=["y1" if tgt.endswith("1") else "y5"])
        if len(a) < 300 or len(b) == 0:
            continue
        y, _ = target_arr(a, tgt)
        if shuffle_rng is not None:
            y = shuffle_rng.permutation(y)
        Xa = a[feats].values
        Xb = b[feats].values
        if kind == "linear":
            sc = StandardScaler().fit(Xa)
            Xa = np.clip(sc.transform(Xa), -5, 5)
            Xb = np.clip(sc.transform(Xb), -5, 5)
        m = make_model(kind, task, scope)
        m.fit(Xa, y)
        p = m.predict_proba(Xb)[:, 1] if task == "clf" else m.predict(Xb)
        out[np.asarray(te.index.get_indexer(b.index))] = p
        if want_imp and scope == "pooled":
            imps = (dict(zip(feats, m.feature_importances_ / max(1, m.feature_importances_.sum()))) if kind == "lgbm"
                    else dict(zip(feats, m.coef_.ravel() if task == "clf" else m.coef_)))
    return out, imps


def walk_forward(panel, feats, kind, tgt, scope, shuffle_seed=None, want_imp=False, last_year=None):
    dates = np.sort(panel.date.unique())
    rng = None if shuffle_seed is None else np.random.default_rng(shuffle_seed)
    preds, imps = [], {}
    years = sorted(panel.date.dt.year.unique())
    for Y in years:
        if Y < FIRST_TEST_YEAR:
            continue
        te = panel[panel.date.dt.year == Y]
        first = te.date.min()
        pos = np.searchsorted(dates, first)
        cutoff = dates[max(0, pos - PURGE - 1)]  # train labels must end strictly before test start
        tr = panel[panel.date <= cutoff]
        te = te.copy()
        p, im = fit_predict(tr, te, feats, kind, tgt, scope, rng, want_imp)
        te["pred"] = p
        preds.append(te[["date", "sym", "y1", "y5", "pred"]])
        if want_imp:
            imps[Y] = im
    return pd.concat(preds).reset_index(drop=True), imps


def yearly_metrics(pr, tgt):
    h = "y1" if tgt.endswith("1") else "y5"
    d = pr.dropna(subset=["pred", h])
    rows = []
    for Y, g in d.groupby(d.date.dt.year):
        ic = g.pred.rank().corr(g[h].rank())
        # within-symbol (time-series) IC / AUC, averaged over symbols
        ics, aucs = [], []
        for s, gs in g.groupby("sym"):
            if gs[h].nunique() > 1 and len(gs) > 30:
                ics.append(gs.pred.rank().corr(gs[h].rank()))
                if tgt.startswith("sign"):
                    aucs.append(roc_auc_score(gs[h] > 0, gs.pred))
        r = dict(year=Y, ic_pooled=ic, ic_sym=np.mean(ics))
        if tgt.startswith("sign"):
            r["auc_pooled"] = roc_auc_score(g[h] > 0, g.pred)
            r["auc_sym"] = np.mean(aucs)
        rows.append(r)
    return pd.DataFrame(rows).set_index("year")
