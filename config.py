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
    MAX_DAILY_LOSS_PCT: Decimal = _decimal("MAX_DAILY_LOSS_PCT", "0.02")
    RISK_PER_TRADE_PCT: Decimal = _decimal("RISK_PER_TRADE_PCT", "0.005")    # equity risked per trade (entry-to-stop)
    MAX_POSITION_PCT: Decimal = _decimal("MAX_POSITION_PCT", "0.30")         # max notional per position, % of equity
    MAX_GROSS_EXPOSURE_PCT: Decimal = _decimal("MAX_GROSS_EXPOSURE_PCT", "0.60")  # max total gross notional, % of equity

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
