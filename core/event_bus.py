import logging
from collections import defaultdict
from typing import Any, Callable

logger = logging.getLogger(__name__)

Handler = Callable[[str, Any], None]


class EventBus:
    """
    Simple synchronous pub/sub bus. Agents subscribe to event topics and
    receive payloads when other agents publish to those topics.
    """

    def __init__(self) -> None:
        self._subscribers: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Handler) -> None:
        self._subscribers[topic].append(handler)
        logger.debug("Subscribed %s to topic '%s'", handler, topic)

    def unsubscribe(self, topic: str, handler: Handler) -> None:
        self._subscribers[topic] = [
            h for h in self._subscribers[topic] if h != handler
        ]

    def publish(self, topic: str, payload: Any) -> None:
        logger.debug("Event '%s': %s", topic, payload)
        for handler in self._subscribers.get(topic, []):
            try:
                handler(topic, payload)
            except Exception:
                logger.exception("Handler %s raised an error on topic '%s'", handler, topic)


# Topics — centralised so they're easy to grep
class Topics:
    MARKET_BAR = "market.bar"
    MARKET_QUOTE = "market.quote"
    SIGNAL_GENERATED = "signal.generated"
    SIGNAL_APPROVED = "signal.approved"
    SIGNAL_REJECTED = "signal.rejected"
    ORDER_SUBMITTED = "order.submitted"
    ORDER_FILLED = "order.filled"
    ORDER_CANCELLED = "order.cancelled"
    ORDER_FAILED = "order.failed"
    PORTFOLIO_UPDATED = "portfolio.updated"
    KILL_SWITCH = "kill.switch"
