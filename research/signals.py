"""Signal construction on daily bars. Every feature at row t uses data with index <= t only."""
from __future__ import annotations
import numpy as np
import pandas as pd

HORIZONS = (1, 3, 5, 10, 20)
MAXWIN = (3, 5, 10, 20)


def rsi_simple(close: pd.Series, period: int = 2) -> pd.Series:
    """RSI exactly as algo/oversold_bounce_strategy.py: simple (non-Wilder) mean of gains/losses
    over the last `period` daily changes."""
    d = close.diff()
    g = d.clip(lower=0).rolling(period).sum() / period
    l = (-d).clip(lower=0).rolling(period).sum() / period
    rs = g / l.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    rsi = rsi.where(~((l == 0) & (g > 0)), 100.0)
    rsi = rsi.where(~((l == 0) & (g == 0)), 50.0)
    return rsi.where(d.rolling(period).count() == period)


def fwd_max(close: pd.Series, n: int, sign: int = 1) -> pd.Series:
    """max over k=1..n of sign*(close[t+k]/close[t]-1) (best favourable close within n days)."""
    a = close.to_numpy(float)
    out = np.full(len(a), np.nan)
    if len(a) > n:
        w = np.lib.stride_tricks.sliding_window_view(a[1:], n)  # w[i] = a[i+1 : i+1+n]
        r = sign * (w / a[: len(w), None] - 1)
        out[: len(w)] = r.max(axis=1)
    return pd.Series(out, index=close.index)


def features(px: pd.DataFrame, vix: pd.Series, vix3m: pd.Series) -> pd.DataFrame:
    """Per-symbol feature frame. px has Open/High/Low/Close."""
    c = px["Close"]
    f = pd.DataFrame({"close": c})
    f["sma200"] = c.rolling(200).mean()
    f["rsi2"] = rsi_simple(c, 2)
    f["mom"] = c.shift(21) / c.shift(252) - 1  # 12-1 month momentum
    f["rv20"] = np.log(c).diff().rolling(20).std() * np.sqrt(252)
    f["vix"] = vix.reindex(f.index).ffill()
    f["vix3m"] = vix3m.reindex(f.index).ffill()
    f["ts"] = f["vix"] / f["vix3m"]
    return f


def add_signals(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    up = f["close"] > f["sma200"]
    for k in (5, 10, 15, 25):
        f[f"osb{k}"] = (f["rsi2"] < k) & up
    f["trend"] = up
    f["mom_pos"] = f["mom"] > 0
    f["trend_mom"] = up & (f["mom"] > 0)
    v = f["vix"]
    f["vix_lt15"] = v < 15
    f["vix_15_20"] = (v >= 15) & (v < 20)
    f["vix_20_30"] = (v >= 20) & (v < 30)
    f["vix_gt30"] = v >= 30
    t = f["ts"]
    f["ts_contango"] = t < 0.9
    f["ts_flat"] = (t >= 0.9) & (t <= 1.0)
    f["ts_backw"] = t > 1.0
    f["short_rsi90"] = (f["rsi2"] > 90) & ~up & f["sma200"].notna()
    # conviction scores (count of agreeing conditions)
    f["bull_score"] = (up.astype(int) + (f["mom"] > 0) + (f["rsi2"] < 10) + (v >= 20) + (t > 1.0)).where(
        f[["sma200", "mom", "rsi2", "vix", "ts"]].notna().all(axis=1))
    dn = (f["close"] < f["sma200"])
    f["bear_score"] = (dn.astype(int) + (f["mom"] < 0) + (f["rsi2"] > 90) + (t > 1.0)).where(
        f[["sma200", "mom", "rsi2", "ts"]].notna().all(axis=1))
    # an OSB(10) event decomposed by how many of the OTHER bullish conditions agree
    f["osb10_extra"] = (f["mom"] > 0).astype(int) + (v >= 20) + (t > 1.0)
    f["osb10_extra"] = f["osb10_extra"].where(f["osb10"])
    return f


def add_forward(f: pd.DataFrame) -> pd.DataFrame:
    """Forward (look-ahead by design: these are OUTCOMES, never used in signals)."""
    f = f.copy()
    c = f["close"]
    for h in HORIZONS:
        f[f"fwd{h}"] = c.shift(-h) / c - 1
        f[f"z{h}"] = f[f"fwd{h}"] / (f["rv20"] * np.sqrt(h / 252))
    for n in MAXWIN:
        f[f"mfe{n}"] = fwd_max(c, n, 1)    # best up move (long)
        f[f"mae{n}"] = fwd_max(c, n, -1)   # best down move (short)
        f[f"mfez{n}"] = f[f"mfe{n}"] / (f["rv20"] * np.sqrt(n / 252))
        f[f"maez{n}"] = f[f"mae{n}"] / (f["rv20"] * np.sqrt(n / 252))
    return f


def build_panel(data: dict[str, pd.DataFrame], symbols: list[str]) -> pd.DataFrame:
    vix = data["^VIX"]["Close"]
    vix3m = data["^VIX3M"]["Close"]
    parts = []
    for s in symbols:
        f = add_forward(add_signals(features(data[s], vix, vix3m)))
        f["sym"] = s
        parts.append(f)
    p = pd.concat(parts)
    p.index.name = "date"
    return p.reset_index()
