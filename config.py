import os
from decimal import Decimal
from dotenv import load_dotenv

load_dotenv()


def _require(key: str) -> str:
    val = os.getenv(key)
    if not val:
        raise EnvironmentError(f"Required environment variable '{key}' is not set. See .env.example.")
    return val


def _bool(key: str, default: bool) -> bool:
    return os.getenv(key, str(default)).strip().lower() in ("true", "1", "yes")


def _decimal(key: str, default: str) -> Decimal:
    return Decimal(os.getenv(key, default))


def _int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


def _float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))


class Config:
    # Broker
    ALPACA_API_KEY: str = _require("ALPACA_API_KEY")
    ALPACA_API_SECRET: str = _require("ALPACA_API_SECRET")
    ALPACA_BASE_URL: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    # Market data feed: "iex" (free, ~2-3% of volume) or "sip" (full consolidated
    # tape; real-time requires Alpaca Algo Trader Plus)
    DATA_FEED: str = os.getenv("DATA_FEED", "iex").strip().lower()

    # Safety
    DRY_RUN: bool = _bool("DRY_RUN", True)
    PAPER_TRADING: bool = _bool("PAPER_TRADING", True)

    # Position sizing & risk
    POSITION_SIZE_PCT: Decimal = _decimal("POSITION_SIZE_PCT", "0.20")  # % of cash per trade
    MAX_DAILY_LOSS_PCT: Decimal = _decimal("MAX_DAILY_LOSS_PCT", "0.02")
    RISK_PER_TRADE_PCT: Decimal = _decimal("RISK_PER_TRADE_PCT", "0.005")    # equity risked per trade (entry-to-stop)
    MAX_POSITION_PCT: Decimal = _decimal("MAX_POSITION_PCT", "0.30")         # max notional per position, % of equity
    MAX_GROSS_EXPOSURE_PCT: Decimal = _decimal("MAX_GROSS_EXPOSURE_PCT", "0.60")  # max total gross notional, % of equity

    # Gap Fill strategy
    GAP_MIN_PCT: float = _float("GAP_MIN_PCT", 0.002)   # 0.2% minimum gap to trade
    GAP_MAX_PCT: float = _float("GAP_MAX_PCT", 0.020)   # 2.0% — above this, skip (macro risk)
    GAP_STOP_MULT: float = _float("GAP_STOP_MULT", 2.0)  # stop = gap × this multiplier
    GAP_EXIT_HOUR: int = _int("GAP_EXIT_HOUR", 14)       # exit by noon if gap hasn't filled

    # Opening Range Breakout strategy
    ORB_RANGE_MINUTES: int = _int("ORB_RANGE_MINUTES", 15)
    ORB_MIN_RANGE_PCT: float = _float("ORB_MIN_RANGE_PCT", 0.001)           # 0.1% minimum range
    ORB_MAX_RANGE_PCT: float = _float("ORB_MAX_RANGE_PCT", 0.008)           # 0.8% — above this, skip
    ORB_GAP_THRESHOLD_PCT: float = _float("ORB_GAP_THRESHOLD_PCT", 0.001)   # 0.1% gap triggers directional bias
    ORB_BREAKOUT_BUFFER_PCT: float = _float("ORB_BREAKOUT_BUFFER_PCT", 0.0005)  # 0.05% clearance past range edge
    ORB_VOLUME_MULT: float = _float("ORB_VOLUME_MULT", 1.5)                  # breakout bar must be ≥ this × avg range vol
    ORB_TARGET_MULT: float = _float("ORB_TARGET_MULT", 2.0)                  # target = range_width × this (2:1 R/R)
    ORB_ENTRY_CUTOFF_HOUR: int = _int("ORB_ENTRY_CUTOFF_HOUR", 15)
    ORB_ENTRY_CUTOFF_MINUTE: int = _int("ORB_ENTRY_CUTOFF_MINUTE", 0)
    ORB_EXIT_HOUR: int = _int("ORB_EXIT_HOUR", 15)
    ORB_EXIT_MINUTE: int = _int("ORB_EXIT_MINUTE", 45)

    # Momentum strategy
    MOM_MIN_MOVE_PCT: float = _float("MOM_MIN_MOVE_PCT", 0.005)    # 0.3% minimum morning move
    MOM_MAX_MOVE_PCT: float = _float("MOM_MAX_MOVE_PCT", 0.02)     # 1.5% — above this, skip
    MOM_EXIT_HOUR: int = _int("MOM_EXIT_HOUR", 15)
    MOM_ALLOW_OVERNIGHT: bool = _bool("MOM_ALLOW_OVERNIGHT", True)        # hold through close, exit next morning
    MOM_OVERNIGHT_EXIT_HOUR: int = _int("MOM_OVERNIGHT_EXIT_HOUR", 10)   # next-day exit hour ET

    # Midday Reversal strategy
    MDR_MIN_EXTREME_PCT: float = _float("MDR_MIN_EXTREME_PCT", 0.003)  # 0.3% min move from open
    MDR_MAX_EXTREME_PCT: float = _float("MDR_MAX_EXTREME_PCT", 0.010)  # 1.0% max — skip macro moves
    MDR_STOP_PCT: float = _float("MDR_STOP_PCT", 0.004)                # stop 0.4% past the extreme
    MDR_WINDOW_START_HOUR: int = _int("MDR_WINDOW_START_HOUR", 12)     # entry window opens at noon
    MDR_WINDOW_END_HOUR: int = _int("MDR_WINDOW_END_HOUR", 13)         # entry window closes at 1pm
    MDR_TARGET_FRACTION: float = _float("MDR_TARGET_FRACTION", 0.3)   # 0.5 = target halfway to session open
    MDR_TREND_DAY_PCT: float = _float("MDR_TREND_DAY_PCT", 0.025)  # skip MDR if morning move > 2.5%
    MDR_EXIT_HOUR: int = _int("MDR_EXIT_HOUR", 15)

    # VWAP Mean Reversion strategy
    VWAP_SIGMA: float = _float("VWAP_SIGMA", 1.5)                          # sigma threshold for long entries
    VWAP_SIGMA_SHORT: float = _float("VWAP_SIGMA_SHORT", 2.0)             # sigma threshold for short entries (higher = long-biased)
    VWAP_MIN_BARS: int = _int("VWAP_MIN_BARS", 30)                         # min regular-session bars before trading
    VWAP_ROLLING_WINDOW: int = _int("VWAP_ROLLING_WINDOW", 20)              # rolling std_dev window (bars)
    VWAP_STOP_SIGMA: float = _float("VWAP_STOP_SIGMA", 2.0)                # stop N×std_dev beyond entry (dynamic)
    VWAP_TARGET_REVERSION_PCT: float = _float("VWAP_TARGET_REVERSION_PCT", 1.0)   # full reversion to VWAP
    VWAP_MAX_TRADES: int = _int("VWAP_MAX_TRADES", 3)                      # max trades per session
    VWAP_COOLDOWN_BARS: int = _int("VWAP_COOLDOWN_BARS", 15)               # min bars between entries
    VWAP_ENTRY_CUTOFF_HOUR: int = _int("VWAP_ENTRY_CUTOFF_HOUR", 15)       # no new entries after this hour
    VWAP_ENTRY_CUTOFF_MINUTE: int = _int("VWAP_ENTRY_CUTOFF_MINUTE", 0)    # … and this minute
    VWAP_EXIT_HOUR: int = _int("VWAP_EXIT_HOUR", 15)
    VWAP_EXIT_MINUTE: int = _int("VWAP_EXIT_MINUTE", 50)

    # PM Momentum strategy
    PMM_MIN_MOVE_PCT: float = _float("PMM_MIN_MOVE_PCT", 0.004)   # min morning move to trade (0.4%)
    PMM_MAX_MOVE_PCT: float = _float("PMM_MAX_MOVE_PCT", 0.018)   # max morning move (1.8%) — above likely exhausted
    PMM_TARGET_MULT: float = _float("PMM_TARGET_MULT", 1.0)       # target = 1× morning move distance from entry
    PMM_ENTRY_HOUR: int = _int("PMM_ENTRY_HOUR", 15)              # entry at 3:00 PM ET
    PMM_ENTRY_MINUTE: int = _int("PMM_ENTRY_MINUTE", 0)
    PMM_EXIT_HOUR: int = _int("PMM_EXIT_HOUR", 15)
    PMM_EXIT_MINUTE: int = _int("PMM_EXIT_MINUTE", 45)

    # VWAP Adaptive Trend Following (ATF)
    ATF_SLOPE_LOOKBACK: int = _int("ATF_SLOPE_LOOKBACK", 30)                    # bars to measure VWAP slope
    ATF_SLOPE_THRESHOLD: float = _float("ATF_SLOPE_THRESHOLD", 0.0003)          # min VWAP slope to declare trend
    ATF_MIN_CONSISTENT_BARS: int = _int("ATF_MIN_CONSISTENT_BARS", 20)          # slope must hold sign for N bars
    ATF_MAX_SIGMA: float = _float("ATF_MAX_SIGMA", 1.2)                         # max deviation at entry (no chasing)
    ATF_STOP_SIGMA: float = _float("ATF_STOP_SIGMA", 1.0)                       # trailing stop = VWAP ± N×std_dev
    ATF_EXHAUSTION_SIGMA: float = _float("ATF_EXHAUSTION_SIGMA", 2.5)           # take profit on overextension
    ATF_MAX_TRADES: int = _int("ATF_MAX_TRADES", 4)                              # max entries per session
    ATF_COOLDOWN_BARS: int = _int("ATF_COOLDOWN_BARS", 20)                       # min bars between entries
    ATF_ENTRY_START_HOUR: int = _int("ATF_ENTRY_START_HOUR", 10)                 # earliest entry hour
    ATF_ENTRY_START_MINUTE: int = _int("ATF_ENTRY_START_MINUTE", 30)             # earliest entry minute
    ATF_ENTRY_CUTOFF_HOUR: int = _int("ATF_ENTRY_CUTOFF_HOUR", 14)              # latest entry hour
    ATF_ENTRY_CUTOFF_MINUTE: int = _int("ATF_ENTRY_CUTOFF_MINUTE", 30)          # latest entry minute
    ATF_EXIT_HOUR: int = _int("ATF_EXIT_HOUR", 15)                               # forced exit hour
    ATF_EXIT_MINUTE: int = _int("ATF_EXIT_MINUTE", 59)                           # forced exit minute

    # Sentiment / Regime detection
    SENTIMENT_ENABLED: bool = _bool("SENTIMENT_ENABLED", True)
    SENTIMENT_VIX_SYMBOL: str = os.getenv("SENTIMENT_VIX_SYMBOL", "UVXY")
    SENTIMENT_BULLISH_THRESHOLD: int = _int("SENTIMENT_BULLISH_THRESHOLD", 2)
    SENTIMENT_BEARISH_THRESHOLD: int = _int("SENTIMENT_BEARISH_THRESHOLD", -2)
    SENTIMENT_CRISIS_THRESHOLD: int = _int("SENTIMENT_CRISIS_THRESHOLD", -5)
    REGIME_BULLISH_POSITION_MULT: float = _float("REGIME_BULLISH_POSITION_MULT", 1.0)
    REGIME_NEUTRAL_POSITION_MULT: float = _float("REGIME_NEUTRAL_POSITION_MULT", 1.0)
    REGIME_BEARISH_POSITION_MULT: float = _float("REGIME_BEARISH_POSITION_MULT", 0.75)
    REGIME_CRISIS_POSITION_MULT: float = _float("REGIME_CRISIS_POSITION_MULT", 0.5)

    # Oversold Bounce strategy (swing / multi-day)
    OSB_RSI_PERIOD: int = _int("OSB_RSI_PERIOD", 2)                        # RSI lookback period
    OSB_RSI_ENTRY: float = _float("OSB_RSI_ENTRY", 25)                     # enter when RSI drops below this
    OSB_RSI_EXIT: float = _float("OSB_RSI_EXIT", 55)                       # exit when RSI recovers above this
    OSB_MA_PERIOD: int = _int("OSB_MA_PERIOD", 200)                        # trend filter — price must be above N-day SMA
    OSB_MAX_HOLD_DAYS: int = _int("OSB_MAX_HOLD_DAYS", 2)                  # max trading days to hold
    OSB_POSITION_PCT: float = _float("OSB_POSITION_PCT", 0.30)             # default position size for OSB (as % of cash)
    OSB_ENTRY_HOUR: int = _int("OSB_ENTRY_HOUR", 15)                       # entry/exit check hour (ET)
    OSB_ENTRY_MINUTE: int = _int("OSB_ENTRY_MINUTE", 50)                   # entry/exit check minute (ET)

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()


config = Config()
