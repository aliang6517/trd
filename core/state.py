from decimal import Decimal
from core.models import OpenPosition, Portfolio


class SharedState:
    def __init__(self) -> None:
        self.portfolio: Portfolio = Portfolio(cash=Decimal(0))
        # One open position per strategy, keyed by strategy name (empty = flat)
        self.open_positions: dict[str, OpenPosition] = {}
        self.killed: bool = False
        # Market regime (set by SentimentService at 9:31 AM)
        self.regime: str = "neutral"          # "bullish" | "neutral" | "bearish" | "crisis"
        self.sentiment_score: int = 0         # raw score (-6 to +4)
        self.sentiment_computed: bool = False  # has today's regime been set?

    def kill(self) -> None:
        self.killed = True


state = SharedState()
