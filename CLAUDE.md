# Trading Bot — Project Guide

## Overview
A local Python trading bot with a multi-agent architecture. Agents handle distinct concerns (data, analysis, execution, risk) and communicate via a shared state/event bus.

## Stack
- **Language**: Python 3.11+
- **Package manager**: `pip` with `requirements.txt` (or `pyproject.toml`)
- **Data**: `pandas`, `numpy`
- **Broker**: Alpaca (paper trading via `alpaca-py`)
- **Scheduling**: `APScheduler` or simple `asyncio` loop
- **Storage**: SQLite (via `sqlite3` or `SQLAlchemy`) for trade history and state
- **Config**: `.env` file via `python-dotenv` — never commit secrets

## Project Layout (target)
```
trd/
├── CLAUDE.md
├── agents.md
├── .env.example          # template for secrets — commit this, not .env
├── requirements.txt
├── main.py               # entry point, wires agents together
├── config.py             # loads and validates env/config
├── agents/
│   ├── __init__.py
│   ├── base.py
│   ├── data_agent.py
│   ├── analysis_agent.py
│   ├── execution_agent.py
│   ├── risk_agent.py
│   └── portfolio_agent.py
├── core/
│   ├── __init__.py
│   ├── event_bus.py      # lightweight pub/sub between agents
│   ├── models.py         # shared dataclasses (Signal, Order, Position, etc.)
│   └── state.py          # shared in-memory state
├── db/
│   ├── __init__.py
│   └── repository.py     # read/write trade history and portfolio snapshots
├── data/
│   └── trading.db        # SQLite (auto-created on first run)
└── tests/
    └── ...
```

## Running Locally
```bash
cp .env.example .env      # fill in API keys
pip install -r requirements.txt
python main.py
```

## Environment Variables (see .env.example)
| Variable | Purpose |
|---|---|
| `BROKER_API_KEY` | Broker/exchange API key |
| `BROKER_API_SECRET` | Broker/exchange API secret |
| `BROKER_BASE_URL` | Live or paper trading endpoint |
| `DRY_RUN` | `true` to simulate orders without submitting |
| `LOG_LEVEL` | `DEBUG` / `INFO` / `WARNING` |

## Conventions
- All agents inherit from a common `BaseAgent` class with `start()` / `stop()` / `run()` methods.
- Agents communicate exclusively through the `EventBus` — no direct calls between agents.
- Orders are never placed when `DRY_RUN=true`; log the intended action instead.
- All monetary values are stored and compared as `Decimal`, not `float`.
- Tests live in `tests/` and mirror the source layout. Run with `pytest`.
- Never log or print raw API keys or secrets.

## Key Design Decisions
- **Paper trading first**: default `DRY_RUN=true` until explicitly disabled.
- **No live trading without explicit confirmation**: the execution agent must validate risk limits before submitting any order.
- **Stateless agents**: each agent reads from shared state / DB and emits events — no agent holds critical state internally that cannot be recovered on restart.
