"""Feature/target construction. Everything at row t uses data up to close of t only."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research import data as rdata  # read-only reuse

ML_DATA = Path(__file__).parent / "data"
UNIVERSE = rdata.UNIVERSE


def load_tnx() -> pd.DataFrame:
    p = ML_DATA / "_TNX.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0, parse_dates=True)
    import yfinance as yf
    ML_DATA.mkdir(exist_ok=True)
    df = yf.download("^TNX", start="2006-01-01", auto_adjust=True, progress=False, multi_level_index=False)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.to_csv(p)
    return df


def rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build():
    px = {s: rdata.load(s)["Close"] for s in UNIVERSE}
    close = pd.DataFrame(px).dropna()
    idx = close.index
    vix = rdata.load("^VIX")["Close"].reindex(idx).ffill()
    vix3 = rdata.load("^VIX3M")["Close"].reindex(idx).ffill()
    irx = rdata.load("^IRX")["Close"].reindex(idx).ffill()
    tnx = load_tnx()["Close"].reindex(idx).ffill()
    lr = np.log(close).diff()
    # market-wide features
    spy_rv20 = lr["SPY"].rolling(20).std() * np.sqrt(252) * 100
    m = pd.DataFrame(index=idx)
    m["vix"] = vix
    m["vix_d1"] = vix.diff(1)
    m["vix_d5"] = vix.diff(5)
    m["vix_pct5"] = vix.pct_change(5)
    m["vix_z60"] = (vix - vix.rolling(60).mean()) / vix.rolling(60).std()
    m["vix_term"] = vix / vix3
    m["vix_minus_rv"] = vix - spy_rv20
    m["irx"] = irx
    m["irx_d5"] = irx.diff(5)
    m["irx_d20"] = irx.diff(20)
    m["tnx"] = tnx
    m["tnx_d5"] = tnx.diff(5)
    m["tnx_d20"] = tnx.diff(20)
    m["slope"] = tnx - irx
    m["dow"] = idx.dayofweek
    ym = pd.Series(idx.to_period("M"), index=idx)
    pos_in_m = ym.groupby(ym).cumcount()
    n_in_m = ym.groupby(ym).transform("size")
    m["tom"] = ((pos_in_m < 3) | (pos_in_m >= n_in_m - 2)).astype(int)
    # universe-level
    ew20 = np.log(close).diff(20).mean(axis=1)
    ew5 = np.log(close).diff(5).mean(axis=1)
    rows = []
    for s in UNIVERSE:
        c = close[s]
        f = pd.DataFrame(index=idx)
        for k in (1, 5, 20, 60, 252):
            f[f"ret{k}"] = np.log(c).diff(k)
        f["rsi2"] = rsi(c, 2)
        f["rsi14"] = rsi(c, 14)
        for k in (20, 50, 200):
            f[f"dsma{k}"] = c / c.rolling(k).mean() - 1
        for k in (5, 20, 60):
            f[f"rv{k}"] = lr[s].rolling(k).std() * np.sqrt(252)
        f["rv_ratio"] = f["rv5"] / f["rv60"]
        f["rel5"] = f["ret5"] - ew5
        f["rel20"] = f["ret20"] - ew20
        f["rel20_spy"] = f["ret20"] - np.log(close["SPY"]).diff(20)
        f["vix_x_ret5"] = m["vix"] * f["ret5"]
        f = f.join(m)
        # targets: trade at close t, earn close t+1 (resp. t+5)
        f["y1"] = c.shift(-1) / c - 1
        f["y5"] = c.shift(-5) / c - 1
        f["sym"] = s
        f["date"] = idx
        rows.append(f)
    panel = pd.concat(rows).reset_index(drop=True)
    feats = [c for c in panel.columns if c not in ("y1", "y5", "sym", "date")]
    panel = panel[panel.date >= pd.Timestamp("2008-01-02")]
    panel = panel.dropna(subset=feats).reset_index(drop=True)
    return panel, feats, close


if __name__ == "__main__":
    p, f, c = build()
    print(p.shape, len(f), p.date.min(), p.date.max())
