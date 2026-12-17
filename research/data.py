"""Download + cache daily data (yfinance). Cached as parquet-free CSV under research/data/."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
UNIVERSE = ["SPY", "QQQ", "IWM", "DIA", "XLF", "XLE", "XLK", "XLV", "GLD", "TLT"]
EXTRA = ["^VIX", "^VIX3M", "^IRX"]


def _path(sym: str) -> Path:
    return DATA_DIR / (sym.replace("^", "_") + ".csv")


def load(sym: str, refresh: bool = False, years: int = 20) -> pd.DataFrame:
    """Adjusted daily OHLC (auto_adjust=True) for sym."""
    p = _path(sym)
    if p.exists() and not refresh:
        return pd.read_csv(p, index_col=0, parse_dates=True)
    import yfinance as yf
    DATA_DIR.mkdir(exist_ok=True)
    start = (pd.Timestamp.today() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
    df = yf.download(sym, start=start, auto_adjust=True, progress=False, multi_level_index=False)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.to_csv(p)
    return df


def load_all() -> dict[str, pd.DataFrame]:
    return {s: load(s) for s in UNIVERSE + EXTRA}


if __name__ == "__main__":
    for s, d in load_all().items():
        print(s, len(d), d.index[0].date(), d.index[-1].date())
