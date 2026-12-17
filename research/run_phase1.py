"""Phase 1: forward-return statistics of signals on the underlyings. Writes research/out/phase1_*.md|csv"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from research.data import UNIVERSE, load_all
from research.signals import HORIZONS, build_panel

OUT = Path(__file__).parent / "out"
SPLIT = pd.Timestamp("2015-01-01")

# name -> (mask expression, direction)
LONG_SIGNALS = {
    "osb5": "osb5", "osb10": "osb10", "osb15": "osb15", "osb25": "osb25",
    "trend(>SMA200)": "trend", "mom12-1>0": "mom_pos", "trend&mom": "trend_mom",
    "vix<15": "vix_lt15", "vix15-20": "vix_15_20", "vix20-30": "vix_20_30", "vix>30": "vix_gt30",
    "VIX/VIX3M<0.9": "ts_contango", "0.9-1.0": "ts_flat", ">1.0 backw": "ts_backw",
}


def spaced(dates: pd.Series, h: int) -> np.ndarray:
    """Greedy de-clustering: keep events at least h trading days (~1.45h calendar days) apart."""
    keep, last = [], None
    gap = pd.Timedelta(days=int(np.ceil(h * 7 / 5)))
    for i, d in enumerate(dates.to_numpy()):
        if last is None or d - last >= gap.to_timedelta64():
            keep.append(i)
            last = d
    return np.array(keep, dtype=int)


def summarize(p: pd.DataFrame, mask: pd.Series, sign: int, label: str, h_t: int = 5) -> dict:
    """Stats for events (mask) vs the unconditional baseline of the same symbols/period.
    sign=-1 means short side: returns are -ret (put-style profit)."""
    ev = p[mask]
    row = {"signal": label, "n": len(ev)}
    if len(ev) == 0:
        return row
    base = p[p["fwd5"].notna()]
    row["n_sym"] = ev["sym"].nunique()
    for h in HORIZONS:
        e = sign * ev[f"fwd{h}"].dropna()
        # baseline = same symbols' drift, weighted to the event symbol mix
        bm = sign * base.groupby("sym")[f"fwd{h}"].mean()
        bl = ev.loc[e.index, "sym"].map(bm)
        row[f"mean{h}%"] = 100 * e.mean()
        row[f"exc{h}%"] = 100 * (e - bl).mean()
        if h in (1, 5, 20):
            row[f"med{h}%"] = 100 * e.median()
            row[f"hit{h}"] = (e > 0).mean()
    # t-stat of excess return at h_t: naive and de-clustered across dates
    e = (sign * ev[f"fwd{h_t}"]).dropna()
    bm = sign * base.groupby("sym")[f"fwd{h_t}"].mean()
    ex = e - ev.loc[e.index, "sym"].map(bm)
    row["t_naive"] = stats.ttest_1samp(ex, 0).statistic if len(ex) > 2 else np.nan
    # date-clustered: average excess across symbols per date, then thin to h_t spacing
    dd = ex.groupby(ev.loc[e.index, "date"]).mean().sort_index()
    idx = spaced(pd.Series(dd.index), h_t)
    sub = dd.iloc[idx]
    row["n_indep"] = len(sub)
    row["t_decl"] = stats.ttest_1samp(sub, 0).statistic if len(sub) > 2 else np.nan
    # options-relevant: sigma-unit moves and max favourable excursion
    zk = "z5"
    row["z5_mean"] = (sign * ev[zk]).mean()
    mf = "mfez5" if sign == 1 else "maez5"
    row["mfe5_z"] = ev[mf].mean()
    row["mfe5_%"] = 100 * ev["mfe5" if sign == 1 else "mae5"].mean()
    row["mfe10_z"] = ev["mfez10" if sign == 1 else "maez10"].mean()
    q = ev["mfez5" if sign == 1 else "maez5"].quantile([.25, .5, .75])
    row["mfe5z_q25/50/75"] = "/".join(f"{x:.2f}" for x in q)
    return row


def table(p, signals: dict[str, tuple[pd.Series, int]], by_period=True) -> pd.DataFrame:
    rows = []
    for lab, (m, sg) in signals.items():
        rows.append(summarize(p, m, sg, lab) | {"period": "all"})
        if by_period:
            for nm, pm in (("<2015", p["date"] < SPLIT), ("2015+", p["date"] >= SPLIT)):
                pp = p[pm]
                rows.append(summarize(pp, m[pm], sg, lab) | {"period": nm})
    return pd.DataFrame(rows)


def md(df: pd.DataFrame, cols=None, fmt=2) -> str:
    cols = cols or list(df.columns)
    d = df[cols].copy()
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.{fmt}f}" if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    OUT.mkdir(exist_ok=True)
    data = load_all()
    p = build_panel(data, UNIVERSE)
    p = p[p["sma200"].notna() & p["vix3m"].notna() & p["mom"].notna()].reset_index(drop=True)
    print("panel", len(p), p["date"].min().date(), p["date"].max().date())
    pieces = []
    KEY = ["signal", "period", "n", "n_indep", "mean1%", "mean5%", "exc5%", "med5%", "hit5", "mean10%", "exc10%",
           "mean20%", "exc20%", "t_naive", "t_decl", "z5_mean", "mfe5_%", "mfe5_z", "mfe10_z", "mfe5z_q25/50/75"]

    # A. pooled across all symbols, single signals
    sig = {k: (p[v], 1) for k, v in LONG_SIGNALS.items()}
    sig["SHORT rsi2>90&<SMA200 (put dir)"] = (p["short_rsi90"], -1)
    A = table(p, sig)
    pieces.append(("A. Pooled (10 symbols), single signals. Returns are in the trade direction; exc = minus symbol drift; "
                   "t_decl = date-clustered, spaced-5d t-stat of 5d excess return", A, KEY))

    # B. conviction levels
    conv = {}
    for k in range(0, 6):
        conv[f"bull_score=={k}"] = (p["bull_score"] == k, 1)
    for k in (2, 3, 4, 5):
        conv[f"bull_score>={k}"] = (p["bull_score"] >= k, 1)
    for k in range(0, 5):
        conv[f"bear_score=={k}"] = (p["bear_score"] == k, -1)
    for k in (2, 3, 4):
        conv[f"bear_score>={k}"] = (p["bear_score"] >= k, -1)
    for k in range(0, 4):
        conv[f"osb10 & extra_conds=={k}"] = (p["osb10_extra"] == k, 1)
    conv["osb10 & vix>=20"] = (p["osb10"] & (p["vix"] >= 20), 1)
    conv["osb10 & vix<20"] = (p["osb10"] & (p["vix"] < 20), 1)
    conv["osb10 & mom>0"] = (p["osb10"] & p["mom_pos"], 1)
    conv["osb10 & backw"] = (p["osb10"] & p["ts_backw"], 1)
    conv["osb25 & vix>=20"] = (p["osb25"] & (p["vix"] >= 20), 1)
    B = table(p, conv)
    pieces.append(("B. Conviction scores (bull: >SMA200, mom>0, RSI2<10, VIX>=20, VIX/VIX3M>1; bear: <SMA200, mom<0, RSI2>90, VIX/VIX3M>1)", B, KEY))

    # C. per symbol for key signals
    rows = []
    for s in UNIVERSE:
        ps = p[p["sym"] == s]
        for lab, m, sg in (("osb10", ps["osb10"], 1), ("osb25", ps["osb25"], 1), ("trend_mom", ps["trend_mom"], 1),
                           ("short_rsi90", ps["short_rsi90"], -1)):
            r = summarize(ps, m, sg, lab)
            r["sym"] = s
            rows.append(r)
            for nm, pm in (("<2015", ps["date"] < SPLIT), ("2015+", ps["date"] >= SPLIT)):
                r = summarize(ps[pm], m[pm], sg, lab) | {"sym": s, "period": nm}
                rows.append(r)
    C = pd.DataFrame(rows)
    C["period"] = C.get("period").fillna("all")
    C["signal"] = C["sym"] + " " + C["signal"]
    pieces.append(("C. Per symbol", C, KEY))

    # D. baseline drift per symbol
    rows = []
    for s in UNIVERSE:
        ps = p[p["sym"] == s]
        r = {"sym": s, "n": len(ps)}
        for h in (1, 5, 20):
            r[f"drift{h}%"] = 100 * ps[f"fwd{h}"].mean()
        r["mfe5_%"] = 100 * ps["mfe5"].mean()
        r["mfe5_z"] = ps["mfez5"].mean()
        r["mfe10_z"] = ps["mfez10"].mean()
        r["z5_mean"] = ps["z5"].mean()
        r["rv20_mean"] = ps["rv20"].mean()
        rows.append(r)
    D = pd.DataFrame(rows)
    pieces.append(("D. Unconditional baseline per symbol (all days)", D, list(D.columns)))

    text = []
    for title, df, cols in pieces:
        df.to_csv(OUT / ("phase1_" + title[0] + ".csv"), index=False)
        text.append(f"### {title}\n\n" + md(df, [c for c in cols if c in df.columns]) + "\n")
    (OUT / "phase1_tables.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
