"""
DailyReviewAgent — end-of-day trade analysis powered by Claude Code CLI.
Runs at 4:00 PM ET. Advisory only — never touches execution or state.

Sends today's trades, round-trip P&L, and current strategy parameters to
Claude (via the `claude` CLI) for win/loss analysis and parameter suggestions.
"""
import json
import logging
import shutil
import subprocess

from config import config
from db.repository import Repository

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a quantitative trading analyst reviewing today's intraday trades on SPY.
You will receive:
  1. A list of every trade (entry and exit legs).
  2. Completed round-trips with P&L.
  3. The current strategy parameters.

Your job:
  - For each round-trip, explain *why* it won or lost. Reference the entry/exit \
prices, timing, and the strategy's logic (gap fill, ORB breakout, momentum \
continuation, midday reversal, VWAP mean reversion, PM momentum).
  - Identify any patterns across today's trades (e.g. "all morning longs lost \
because the trend was down", "VWAP entries triggered too early").
  - Suggest concrete parameter changes if the data supports them. Reference the \
parameter name and propose a new value with reasoning. If today's sample is too \
small to justify a change, say so.
  - Be concise and direct. Use bullet points. No filler.\
"""


class DailyReviewAgent:
    def __init__(self, repo: Repository) -> None:
        self._repo = repo

    def run(self) -> None:
        trades = self._repo.get_trades_today()
        summary = self._repo.get_trades_summary_today()

        if not trades:
            logger.info("DailyReviewAgent: no trades today.")
            return

        trade_data = self._build_trade_data(trades, summary)
        params_data = self._build_params()
        prompt = (
            f"## Today's Trades\n\n{trade_data}\n\n"
            f"## Current Strategy Parameters\n\n{params_data}\n\n"
            "Analyze each round-trip, identify patterns, and suggest "
            "any parameter optimizations supported by today's data."
        )

        if not shutil.which("claude"):
            logger.warning(
                "DailyReviewAgent: `claude` CLI not found on PATH — "
                "falling back to raw trade log."
            )
            logger.info("\n%s", trade_data)
            return

        logger.info("DailyReviewAgent: sending %d trades to Claude for analysis ...", len(trades))

        try:
            result = subprocess.run(
                [
                    "claude",
                    "-p", prompt,
                    "--system-prompt", SYSTEM_PROMPT,
                    "--model", "sonnet",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode != 0:
                logger.error("claude CLI failed (rc=%d): %s", result.returncode, result.stderr.strip())
                logger.info("\n%s", trade_data)
                return
            analysis = result.stdout.strip()
        except subprocess.TimeoutExpired:
            logger.error("DailyReviewAgent: claude CLI timed out after 120s.")
            logger.info("\n%s", trade_data)
            return
        except Exception:
            logger.exception("DailyReviewAgent: claude CLI call failed.")
            logger.info("\n%s", trade_data)
            return

        logger.info("\n=== Daily Trade Review (Claude Analysis) ===\n%s\n===", analysis)

    # ------------------------------------------------------------------

    def _build_trade_data(self, trades: list[dict], summary: list[dict]) -> str:
        # Individual legs
        trade_lines = []
        for t in trades:
            meta_str = ""
            if t.get("metadata"):
                try:
                    meta = json.loads(t["metadata"])
                    parts = []
                    if "sigma" in meta:
                        parts.append(f"sigma={meta['sigma']}")
                    if "slope" in meta:
                        parts.append(f"slope={meta['slope']}")
                    if "rsi" in meta:
                        parts.append(f"rsi={meta['rsi']}")
                    if "exit_reason" in meta:
                        parts.append(f"exit={meta['exit_reason']}")
                    if parts:
                        meta_str = "  " + "  ".join(parts)
                except (json.JSONDecodeError, TypeError):
                    pass
            trade_lines.append(
                f"  {t['filled_at'][:19]}  {t['side']:4s} {t['symbol']:5s} "
                f"x{t['quantity']:.0f} @ ${t['fill_price']:.4f}  "
                f"strategy={t.get('strategy', 'N/A')}  trade_id={t.get('trade_id', 'N/A')[:8]}"
                f"{meta_str}"
            )

        # Round-trips with P&L
        round_trips = []
        total_pnl = 0.0
        wins = 0
        for r in summary:
            prices = [float(p) for p in r["prices"].split(",")]
            sides = r["sides"].split(",")
            qtys = [float(q) for q in r["quantities"].split(",")]
            strategy = r.get("strategy", "?")

            if len(prices) == 2 and len(sides) == 2:
                entry_idx = 0 if sides[0] in ("BUY", "SELL") else 1
                exit_idx = 1 - entry_idx
                entry_p, exit_p = prices[entry_idx], prices[exit_idx]
                qty = qtys[entry_idx]
                direction = "long" if sides[entry_idx] == "BUY" else "short"
                pnl = (exit_p - entry_p) * qty if direction == "long" else (entry_p - exit_p) * qty
                total_pnl += pnl
                result = "WIN" if pnl > 0 else "LOSS"
                if pnl > 0:
                    wins += 1
                round_trips.append(
                    f"  [{strategy:10s}] {result:4s}  {direction:5s}  "
                    f"entry=${entry_p:.4f}  exit=${exit_p:.4f}  "
                    f"qty={qty:.0f}  pnl=${pnl:+.2f}  "
                    f"{r['entry_time'][11:19]} -> {r['exit_time'][11:19]}"
                )
            else:
                round_trips.append(
                    f"  [{strategy:10s}] INCOMPLETE — "
                    f"prices={r['prices']}  sides={r['sides']}"
                )

        total = len(round_trips)
        win_rate = f"{wins}/{total} ({100 * wins // total if total else 0}%)"

        parts = [
            f"Trades today: {len(trades)}  |  Round-trips: {total}  |  "
            f"Win rate: {win_rate}  |  Net P&L: ${total_pnl:+.2f}",
            "",
            "All trades (individual legs):",
            "\n".join(trade_lines),
            "",
            "Completed round-trips:",
            "\n".join(round_trips) if round_trips else "  (none)",
        ]
        return "\n".join(parts)

    def _build_params(self) -> str:
        return (
            "Gap Fill:\n"
            f"  GAP_MIN_PCT={config.GAP_MIN_PCT}  GAP_MAX_PCT={config.GAP_MAX_PCT}  "
            f"GAP_STOP_MULT={config.GAP_STOP_MULT}  GAP_EXIT_HOUR={config.GAP_EXIT_HOUR}\n"
            "\n"
            "Opening Range Breakout (ORB):\n"
            f"  ORB_RANGE_MINUTES={config.ORB_RANGE_MINUTES}  "
            f"ORB_MIN_RANGE_PCT={config.ORB_MIN_RANGE_PCT}  ORB_MAX_RANGE_PCT={config.ORB_MAX_RANGE_PCT}\n"
            f"  ORB_BREAKOUT_BUFFER_PCT={config.ORB_BREAKOUT_BUFFER_PCT}  "
            f"ORB_VOLUME_MULT={config.ORB_VOLUME_MULT}  ORB_TARGET_MULT={config.ORB_TARGET_MULT}\n"
            f"  ORB_EXIT_HOUR={config.ORB_EXIT_HOUR}  ORB_EXIT_MINUTE={config.ORB_EXIT_MINUTE}\n"
            "\n"
            "Momentum:\n"
            f"  MOM_MIN_MOVE_PCT={config.MOM_MIN_MOVE_PCT}  MOM_MAX_MOVE_PCT={config.MOM_MAX_MOVE_PCT}  "
            f"MOM_EXIT_HOUR={config.MOM_EXIT_HOUR}\n"
            f"  MOM_ALLOW_OVERNIGHT={config.MOM_ALLOW_OVERNIGHT}  "
            f"MOM_OVERNIGHT_EXIT_HOUR={config.MOM_OVERNIGHT_EXIT_HOUR}\n"
            "\n"
            "Midday Reversal:\n"
            f"  MDR_MIN_EXTREME_PCT={config.MDR_MIN_EXTREME_PCT}  "
            f"MDR_MAX_EXTREME_PCT={config.MDR_MAX_EXTREME_PCT}  MDR_STOP_PCT={config.MDR_STOP_PCT}\n"
            f"  MDR_WINDOW_START_HOUR={config.MDR_WINDOW_START_HOUR}  "
            f"MDR_WINDOW_END_HOUR={config.MDR_WINDOW_END_HOUR}  "
            f"MDR_TARGET_FRACTION={config.MDR_TARGET_FRACTION}  MDR_EXIT_HOUR={config.MDR_EXIT_HOUR}\n"
            "\n"
            "VWAP Mean Reversion:\n"
            f"  VWAP_SIGMA={config.VWAP_SIGMA}  VWAP_SIGMA_SHORT={config.VWAP_SIGMA_SHORT}  "
            f"VWAP_MIN_BARS={config.VWAP_MIN_BARS}\n"
            f"  VWAP_ROLLING_WINDOW={config.VWAP_ROLLING_WINDOW}  "
            f"VWAP_STOP_SIGMA={config.VWAP_STOP_SIGMA}  "
            f"VWAP_TARGET_REVERSION_PCT={config.VWAP_TARGET_REVERSION_PCT}\n"
            f"  VWAP_MAX_TRADES={config.VWAP_MAX_TRADES}  VWAP_COOLDOWN_BARS={config.VWAP_COOLDOWN_BARS}  "
            f"VWAP_ENTRY_CUTOFF_HOUR={config.VWAP_ENTRY_CUTOFF_HOUR}\n"
            f"  VWAP_EXIT_HOUR={config.VWAP_EXIT_HOUR}  VWAP_EXIT_MINUTE={config.VWAP_EXIT_MINUTE}\n"
            "\n"
            "PM Momentum:\n"
            f"  PMM_MIN_MOVE_PCT={config.PMM_MIN_MOVE_PCT}  PMM_MAX_MOVE_PCT={config.PMM_MAX_MOVE_PCT}  "
            f"PMM_TARGET_MULT={config.PMM_TARGET_MULT}\n"
            f"  PMM_ENTRY_HOUR={config.PMM_ENTRY_HOUR}:{config.PMM_ENTRY_MINUTE:02d}  "
            f"PMM_EXIT_HOUR={config.PMM_EXIT_HOUR}:{config.PMM_EXIT_MINUTE:02d}\n"
        )
