"""Cache extra symbols under research/rotation/data/ (adjusted daily OHLC)."""
from pathlib import Path
import sys
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research import data as base

D = Path(__file__).parent / "data"
EXTRA = ["XLB", "XLI", "XLP", "XLU", "XLY", "EFA", "EEM", "IEF", "SHY", "DBC",
         "SSO", "UPRO", "QLD", "TQQQ", "TMF", "BIL", "VNQ"]


def fetch(sym):
    import yfinance as yf
    p = D / f"{sym}.csv"
    if p.exists():
        return
    df = yf.download(sym, start="2005-01-01", auto_adjust=True, progress=False, multi_level_index=False)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.to_csv(p)


def load(sym):
    p = D / f"{sym}.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0, parse_dates=True)
    return base.load(sym)


if __name__ == "__main__":
    D.mkdir(exist_ok=True)
    for s in EXTRA:
        fetch(s)
    for s in EXTRA + base.UNIVERSE + base.EXTRA:
        d = load(s)
        print(s, len(d), d.index[0].date(), d.index[-1].date())
