# Trading Bot — Project Guide

## Overview
A Python trading bot running 8 strategies on SPY via Alpaca. Services handle data, risk, execution, and portfolio management, communicating through a shared state and event bus. A sentiment service detects market regime at open and adjusts strategy behavior dynamically.

## Stack
- **Language**: Python 3.11+
- **Package manager**: `pip` with `requirements.txt`
- **Broker**: Alpaca (`alpaca-py`) — paper or live via `PAPER_TRADING` flag
- **Scheduling**: `APScheduler`
- **Storage**: SQLite for trade history (with round-trip tracking and signal metadata)
- **Config**: `.env` file via `python-dotenv` — never commit secrets
- **Deployment**: Docker + docker-compose, designed for EC2

## Project Layout
```
trd/
├── CLAUDE.md
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── main.py               # entry point — APScheduler + signal loop
├── config.py             # loads all env vars with defaults
├── algo/                 # strategy implementations
│   ├── gap_fill_strategy.py
│   ├── orb_strategy.py
│   ├── momentum_strategy.py
│   ├── midday_reversal_strategy.py
│   ├── vwap_reversion_strategy.py
│   ├── vwap_trend_strategy.py
│   ├── pm_momentum_strategy.py
│   └── oversold_bounce_strategy.py
├── services/
│   ├── data_service.py        # Alpaca bar fetching
│   ├── risk_service.py        # signal validation, sizing, regime multiplier
│   ├── execution_service.py   # order submission (DRY_RUN aware)
│   ├── portfolio_service.py   # cash/P&L tracking, round-trip logging
│   └── sentiment_service.py   # daily regime detection at 9:31 AM ET
├── core/
│   ├── event_bus.py      # pub/sub between services
│   ├── models.py         # Bar, Signal, Order, OpenPosition, Portfolio
│   └── state.py          # shared state (regime, positions, P&L)
├── db/
│   └── repository.py     # SQLite trade history with metadata
├── agents/
│   ├── daily_review_agent.py
│   └── market_research_agent.py
└── backtest/
    ├── main.py           # intraday 1-min bar replay (all strategies)
    ├── osb.py            # OSB parameter grid search
    ├── mdr.py            # MDR parameter grid search
    ├── atf.py            # ATF parameter grid search
    └── trend.py          # daily trend-following replay
```

## Running Locally
```bash
cp .env.example .env      # fill in Alpaca API keys
pip install -r requirements.txt
python main.py
```

## Docker
```bash
docker compose up -d
docker compose logs -f
```

## Environment Variables (see .env.example)
| Variable | Purpose |
|---|---|
| `ALPACA_API_KEY` | Alpaca API key |
| `ALPACA_API_SECRET` | Alpaca API secret |
| `ALPACA_BASE_URL` | Paper or live endpoint |
| `DRY_RUN` | `true` to simulate orders without submitting |
| `PAPER_TRADING` | `true` for paper, `false` for live trading |
| `SENTIMENT_ENABLED` | `true` to enable regime detection at open |
| `LOG_LEVEL` | `DEBUG` / `INFO` / `WARNING` |

## Conventions
- All monetary values are stored and compared as `Decimal`, not `float`.
- Strategies implement `on_bars()` for entry signals and `check_exit()` for exit logic.
- Services communicate through `EventBus` and `SharedState` — no direct calls between services.
- Orders are never placed when `DRY_RUN=true`; log the intended action instead.
- Short orders use whole shares only (fractional shares not supported for shorts).
- Trade history uses `round_trip_id` to pair entry/exit legs and stores signal `metadata` as JSON.
- Never log or print raw API keys or secrets.
- Tests live in `tests/` and mirror the source layout. Run with `pytest`.

## Key Design Decisions
- **Paper trading first**: `DRY_RUN=true` and `PAPER_TRADING=true` by default.
- **Risk before execution**: RiskService validates all signals (daily loss limit, regime checks, position sizing) before any order reaches ExecutionService.
- **Dynamic regime adaptation**: SentimentService computes regime at 9:31 AM ET. VWAP strategies flip sigma thresholds based on regime. Crisis mode blocks longs entirely.
- **Overnight strategies**: Oversold Bounce (`allow_overnight=True`) holds positions across sessions. All other strategies are intraday only.
- **Signal flow**: Strategy `on_bars()` -> Signal -> RiskService -> ExecutionService -> PortfolioService.
