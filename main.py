"""
Trading Bot — main entry point.

Architecture:
  Execution is purely algorithmic. Seven strategies run on a deterministic
  signal loop every 60 seconds. No AI is involved in trade decisions.

  Two Claude-powered advisory agents run on a separate schedule:
    - MarketResearchAgent  09:00 ET  — morning briefing before open
    - DailyReviewAgent     16:00 ET  — end-of-day trade analysis

Tick flow (every 60s during market hours):
  1. Fetch SPY bars from Alpaca
  2. For every strategy holding a position: run its check_exit()
  3. Run every strategy's on_bars() (own position or None); each signal goes on
  4. RiskService  → one position per strategy, no opposite direction on a symbol,
                    gross exposure cap, risk-based sizing, daily loss limit
  5. ExecutionService → submit market order
  6. PortfolioService → record fill, mark-to-market, persist snapshot

Strategy priority order (signals are processed in this order each tick):
  1. GapFillStrategy         — fires at 9:30 ET on qualifying gaps
  2. ORBStrategy             — fires after 9:45 ET on range breakouts
  3. MomentumStrategy        — fires at 10:00 ET on 30-min trend continuation
  4. MidDayReversalStrategy  — fires 12:00–14:00 ET on midday exhaustion moves
  5. VWAPReversionStrategy   — fires 10:00–14:30 ET on VWAP sigma extremes
  6. VWAPTrendStrategy       — fires 10:30–14:30 ET on sustained VWAP slope
  7. PMmomentumStrategy      — fires at 15:00 ET on afternoon levered-ETF rebalancing
"""
import argparse
import logging
import signal
import sys

import pytz
from apscheduler.schedulers.blocking import BlockingScheduler

from agents.daily_review_agent import DailyReviewAgent
from agents.market_research_agent import MarketResearchAgent
from algo.gap_fill_strategy import GapFillStrategy
from algo.midday_reversal_strategy import MidDayReversalStrategy
from algo.momentum_strategy import MomentumStrategy
from algo.orb_strategy import ORBStrategy
from algo.oversold_bounce_strategy import OversoldBounceStrategy
from algo.pm_momentum_strategy import PMmomentumStrategy
from algo.vwap_reversion_strategy import VWAPReversionStrategy
from algo.vwap_trend_strategy import VWAPTrendStrategy
from config import config
from core.event_bus import EventBus
from core.state import state
from db.repository import Repository
from services.data_service import DataService
from services.execution_service import ExecutionService
from services.portfolio_service import PortfolioService
from services.risk_service import RiskService
from services.sentiment_service import SentimentService

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)-8s %(name)-20s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

SYMBOLS = ["SPY"]


def warmup_strategies(data_svc: DataService, strategies: list) -> None:
    """
    Replay today's session bars through all strategies to rebuild their
    internal state (session_open, VWAP accumulators, ORB range, morning_close,
    session highs/lows, trend lookback deques, etc.).

    Called once at startup so a late-started bot has correct state.
    No trades are executed — signals are generated but discarded.

    After replay, _trade_taken is reset for strategies whose entry window
    is still open, so they can still fire on the next live bar. Strategies
    whose window has passed keep _trade_taken=True (correctly reflecting
    that they either already fired or missed their chance).
    """
    bars = data_svc.fetch_session_bars(symbols=SYMBOLS)
    if not bars:
        logger.info("No session bars to backfill (market may not be open yet).")
        return

    logger.info("Warming up %d strategies with %d backfill bars ...", len(strategies), len(bars))

    # Track which strategies fired a signal during warmup
    fired: set[str] = set()

    for bar in bars:
        bars_by_symbol = {bar.symbol: bar}
        for strategy in strategies:
            signal_obj = strategy.on_bars(bars_by_symbol, open_position=None)
            if signal_obj is not None:
                fired.add(strategy.name)

    # Reset _trade_taken for strategies that fired during warmup.
    # Their signal was never actually executed, so they should be allowed
    # to fire again on the next live bar if conditions still hold.
    #
    # Exception: strategies with a narrow, one-shot window (gap_fill fires
    # only at 9:30, momentum only at 10:00, pm_momentum only at 15:00).
    # For these, if the window has passed, the signal is gone regardless —
    # on_bars() will return None because the time check fails, so resetting
    # _trade_taken is harmless (they won't fire again anyway).
    for strategy in strategies:
        if strategy.name in fired and hasattr(strategy, "_trade_taken"):
            strategy._trade_taken = False
            logger.info(
                "Warmup: reset _trade_taken for '%s' (signal was not executed).",
                strategy.name,
            )

    # VWAP strategies track trades_this_session — reset since none were executed
    for strategy in strategies:
        if hasattr(strategy, "_trades_this_session"):
            strategy._trades_this_session = 0

    logger.info("Warmup complete. Strategies have correct session state.")


def flatten_all(
    data_svc: DataService,
    exec_svc: ExecutionService,
    portfolio_svc: PortfolioService,
    reason: str,
) -> None:
    """Close EVERY open position (one market order per strategy's qty)."""
    bars = data_svc.fetch(symbols=SYMBOLS)
    bars_by_symbol = {b.symbol: b for b in bars} if bars else {}
    for pos in list(state.open_positions.values()):
        order = exec_svc.execute_exit(pos, bars_by_symbol, reason)
        if order:
            portfolio_svc.on_exit(order, pos, reason)
        else:
            logger.error("%s: failed to flatten %s (%s) - will retry next tick",
                         reason, pos.symbol, pos.strategy)


def tick(
    data_svc: DataService,
    strategies: list,
    risk_svc: RiskService,
    exec_svc: ExecutionService,
    portfolio_svc: PortfolioService,
) -> None:
    if state.killed:
        # Flatten every open position - a kill with open positions must not
        # leave them unmonitored (stops would never be checked again).
        if state.open_positions:
            flatten_all(data_svc, exec_svc, portfolio_svc, "kill_switch")
            return
        logger.warning("Kill switch active — skipping tick.")
        return

    # 1. Fetch bars
    bars = data_svc.fetch(symbols=SYMBOLS)
    if not bars:
        return

    bars_by_symbol = {b.symbol: b for b in bars}
    latest_spy_bar = bars_by_symbol.get("SPY")

    # 2. Exit check — every strategy with a position decides whether to close it.
    #    Exits are market orders for that strategy's qty only.
    for strategy in strategies:
        pos = state.open_positions.get(strategy.name)
        if pos is None:
            continue
        exit_reason = strategy.check_exit(bars_by_symbol, pos)
        if exit_reason:
            order = exec_svc.execute_exit(pos, bars_by_symbol, exit_reason)
            if order:
                portfolio_svc.on_exit(order, pos, exit_reason)

    # 3. Entry check — EVERY strategy sees every bar (its own open position or
    #    None) so state machines stay in sync; signals go risk -> exec -> portfolio.
    for strategy in strategies:
        signal_obj = strategy.on_bars(bars_by_symbol, state.open_positions.get(strategy.name))
        if signal_obj is None:
            continue
        approved, result = risk_svc.check_signal(signal_obj)
        if not approved:
            logger.info("Signal rejected [%s]: %s", strategy.name, result)
            continue

        order = exec_svc.execute_entry(result, bars_by_symbol)
        if order:
            portfolio_svc.on_fill(order, result)

    # 4. Persist portfolio snapshot and evaluate mark-to-market kill switch
    portfolio_svc.sync(latest_bar=latest_spy_bar)


def main() -> None:
    parser = argparse.ArgumentParser(description="Trading Bot")
    parser.add_argument(
        "--review-now", action="store_true",
        help="Run the daily review immediately and exit",
    )
    args = parser.parse_args()

    logger.info("=== Trading Bot starting ===")
    logger.info("DRY_RUN=%s", config.DRY_RUN)

    repo = Repository()
    bus = EventBus()

    data_svc = DataService()
    exec_svc = ExecutionService()
    portfolio_svc = PortfolioService(state, repo, bus)
    risk_svc = RiskService(state, bus)

    # Strategies in priority order (first signal wins when flat)
    strategies = [
        # GapFillStrategy(),        # disabled: t=1.0, Y1 negative, 94% of P&L from 5 trades (stress test 2026-12) — 9:30 ET — fade opening gaps
        # ORBStrategy(),            # disabled: PF 0.93 with risk-based sizing (2026-12) — 9:45 ET — opening range breakout
        # MomentumStrategy(),       # disabled: -2.3%/yr net (SIP backtest, 2026-12) — 10:00 ET — 30-min momentum continuation
        # MidDayReversalStrategy(), # disabled: -0.6%/yr, fails out-of-sample (2026-12) — 12:00–14:00 ET — fade midday extremes
        # VWAPReversionStrategy(),  # disabled: 408 trades, PF 1.01 — churns and hogs the slot (2026-12) — 10:00–14:30 ET — VWAP mean reversion
        # VWAPTrendStrategy(),      # disabled: gross edge 1.65x cost, negative at 4x slippage (stress test 2026-12) — 10:30–14:30 ET — VWAP trend following
        # PMmomentumStrategy(),     # disabled: negative gross edge, negative in every perturbation (stress test 2026-12) — 15:00 ET — afternoon momentum
        OversoldBounceStrategy(),   # 15:50 ET — swing: buy RSI(2) oversold in uptrend
    ]

    # Warm up strategies with today's session bars (handles late starts)
    warmup_strategies(data_svc, strategies)

    # Sentiment service — computes market regime at open
    sentiment_svc = SentimentService(state)

    # Advisory agents (Claude-powered, never execute trades)
    review_agent = DailyReviewAgent(repo)
    research_agent = MarketResearchAgent(data_svc)

    if args.review_now:
        logger.info("Running daily review now (--review-now).")
        review_agent.run()
        repo.close()
        return

    portfolio_svc.start()
    # Rebuild overnight positions (the process exits at 16:00) and reconcile with broker
    portfolio_svc.restore_positions()

    # Compute market regime at startup
    sentiment_svc.compute_regime()

    et = pytz.timezone("America/New_York")
    scheduler = BlockingScheduler(timezone=et)

    # Core trading loop — every 60 seconds
    scheduler.add_job(
        lambda: tick(data_svc, strategies, risk_svc, exec_svc, portfolio_svc),
        "interval",
        seconds=60,
        id="tick",
        max_instances=1,
    )

    # Daily P&L reset at session open (9:30 AM ET) — keeps loss limit truly daily
    scheduler.add_job(
        portfolio_svc.reset_daily,
        "cron",
        hour=9, minute=30,
        id="daily_pnl_reset",
    )

    # Sentiment: compute market regime at 9:31 AM ET (after first bar)
    scheduler.add_job(
        sentiment_svc.compute_regime,
        "cron",
        hour=9, minute=31,
        id="sentiment_open",
    )

    # Advisory: morning briefing at 9:00 AM ET
    scheduler.add_job(
        research_agent.run,
        "cron",
        hour=9, minute=0,
        id="morning_research",
    )

    # End-of-day: run daily review then shut down at 4:00 PM ET
    def end_of_day():
        logger.info("=== End of day — running daily review and shutting down ===")
        review_agent.run()
        repo.close()
        scheduler.shutdown(wait=False)
        sys.exit(0)

    scheduler.add_job(
        end_of_day,
        "cron",
        hour=16, minute=0,
        id="end_of_day",
    )

    def shutdown(signum, frame):
        logger.info("Shutdown signal received.")
        scheduler.shutdown(wait=False)
        repo.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    logger.info("Scheduler running.")
    logger.info("  Trade loop   : every 60s")
    logger.info("  Sentiment    : 09:31 ET daily")
    logger.info("  Research     : 09:00 ET daily")
    logger.info("  EOD shutdown : 16:00 ET daily (review + exit)")
    logger.info("  Strategies   : %s", [s.name for s in strategies])
    logger.info("  Regime       : %s (score=%d)", state.regime, state.sentiment_score)
    scheduler.start()


if __name__ == "__main__":
    main()
