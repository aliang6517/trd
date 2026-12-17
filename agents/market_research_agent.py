"""
MarketResearchAgent — morning market snapshot.
Runs at 9:00 AM ET, before market open. Advisory only — never touches execution.

Logs a structured market snapshot. Paste the output into Claude Code
for a strategy outlook if desired.
"""
import logging

from config import config
from core.models import Bar
from services.data_service import DataService

logger = logging.getLogger(__name__)

SECTOR_ETFS = ["XLK", "XLF", "XLY", "XLE", "XLV", "XLI", "XLP", "XLB", "XLU", "XLRE"]
VOLATILITY_PROXY = "VIXY"
MARKET_SYMBOLS = ["SPY", "QQQ", "IWM", "DIA"]


class MarketResearchAgent:
    def __init__(self, data_service: DataService) -> None:
        self._data = data_service

    def run(self) -> None:
        all_symbols = MARKET_SYMBOLS + SECTOR_ETFS + [VOLATILITY_PROXY]
        bars = self._data.fetch(symbols=all_symbols)

        if not bars:
            logger.warning("MarketResearchAgent: no data available at open.")
            return

        logger.info("\n%s", self._build_snapshot(bars))

    # ------------------------------------------------------------------

    def _build_snapshot(self, bars: list[Bar]) -> str:
        bars_by_symbol = {b.symbol: b for b in bars}

        def fmt(symbol: str) -> str:
            b = bars_by_symbol.get(symbol)
            if b is None:
                return f"  {symbol:6s}: no data"
            chg = float(b.close - b.open) / float(b.open) * 100
            return (
                f"  {symbol:6s}: close={float(b.close):.4f}  "
                f"chg={chg:+.2f}%  "
                f"range={float(b.high - b.low):.4f}  "
                f"vol={b.volume:,}"
            )

        market_lines = "\n".join(fmt(s) for s in MARKET_SYMBOLS)
        sector_lines = "\n".join(fmt(s) for s in SECTOR_ETFS)
        vix_line = fmt(VOLATILITY_PROXY)

        spy = bars_by_symbol.get("SPY")
        gap_note = ""
        if spy:
            # Gap estimate requires prev close — not available here, just show open vs close
            gap_note = f"\n  SPY open={float(spy.open):.4f}  close={float(spy.close):.4f}"

        return (
            f"=== Morning Market Snapshot ===\n"
            f"\nBroad market:\n{market_lines}"
            f"\nSPY gap context:{gap_note}\n"
            f"\nSector ETFs:\n{sector_lines}\n"
            f"\nVolatility (VIXY):\n{vix_line}\n"
            f"\nStrategy parameters today:\n"
            f"  oversold_bounce: RSI({config.OSB_RSI_PERIOD}) < {config.OSB_RSI_ENTRY:g} above {config.OSB_MA_PERIOD}-day SMA, exit RSI > {config.OSB_RSI_EXIT:g} or {config.OSB_MAX_HOLD_DAYS} days\n"
            f"==============================="
        )
