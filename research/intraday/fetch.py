"""Fetch/convert 1-min SIP bars into data/<SYM>.parquet (UTC index, float OHLCV)."""
import sys, pickle, os
sys.path.insert(0, "/Users/andyliang/Documents/GitHub/trd")
from datetime import datetime, timedelta, timezone
import pandas as pd
D = os.path.join(os.path.dirname(__file__), "data")

def to_df(bars):
    return pd.DataFrame({
        "open": [float(b.open) for b in bars], "high": [float(b.high) for b in bars],
        "low": [float(b.low) for b in bars], "close": [float(b.close) for b in bars],
        "volume": [b.volume for b in bars]},
        index=pd.DatetimeIndex([b.timestamp for b in bars], tz="UTC")).sort_index()

def convert_spy():
    bars, _ = pickle.load(open(f"{D}/spy_1m.pkl", "rb"))
    to_df(bars).to_pickle(f"{D}/SPY.pkl")

def fetch(symbols, start):
    from config import config
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import DataFeed
    c = StockHistoricalDataClient(api_key=config.ALPACA_API_KEY, secret_key=config.ALPACA_API_SECRET)
    end = datetime.now(timezone.utc) - timedelta(minutes=20)
    for s in symbols:
        r = c.get_stock_bars(StockBarsRequest(symbol_or_symbols=[s], timeframe=TimeFrame.Minute,
                             start=start, end=end, feed=DataFeed.SIP))
        rows = r[s]
        df = pd.DataFrame({"open":[b.open for b in rows],"high":[b.high for b in rows],"low":[b.low for b in rows],
            "close":[b.close for b in rows],"volume":[int(b.volume) for b in rows]},
            index=pd.DatetimeIndex([b.timestamp for b in rows], tz="UTC")).sort_index()
        df.to_pickle(f"{D}/{s}.pkl"); print(s, len(df), df.index[0], df.index[-1])

if __name__ == "__main__":
    if sys.argv[1] == "spy": convert_spy()
    else: fetch(sys.argv[1:], datetime(2023,12,18,tzinfo=timezone.utc))
