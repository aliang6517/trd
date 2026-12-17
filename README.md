# TRD — SPY Oversold Bounce Trading Bot

Local python trading bot running a single algorithmic strategy (Oversold Bounce). Params can be freely adjusted in the environment file.

## Quick Start

```bash
cp .env.example .env      # fill in Alpaca API keys
pip install -r requirements.txt
python main.py             # paper trading (DRY_RUN=true by default)
python backtest.py         # intraday backtest (1-min bars, 60 days)
```

### Docker

```bash
docker compose up -d       # runs on EC2 or any Docker host
docker compose logs -f     # tail logs
```

The bot persists its SQLite database via a volume mount at `./data/`.

---

## Strategies

### Oversold Bounce (swing, multi-day hold)

| Strategy | Entry | Core Idea |
|---|---|---|
| **Oversold Bounce** | 15:50 ET | Buy when RSI(2) drops below threshold while price is above 200-day SMA |

---

## Sentiment & Regime Detection

At 9:31 AM ET, the `SentimentService` computes a composite score from:
- SPY close vs 200-day and 20-day SMA
- 5-day return direction
- Opening gap magnitude
- UVXY change (VIX proxy — real-time on Alpaca IEX feed)

The score maps to a regime: **bullish**, **neutral**, **bearish**, or **crisis**.

**How regime affects trading:**
- **Position sizing**: bearish reduces to 75%, crisis to 50%
- **Crisis mode**: longs are blocked entirely by the risk service

---

## Risk Management

- **Risk-based sizing**: qty = equity x `RISK_PER_TRADE_PCT` x regime x strength / |entry - stop|, capped by `MAX_POSITION_PCT`
- **Regime multiplier**: position size scales down in bearish/crisis regimes
- **Daily loss limit**: kill switch at `MAX_DAILY_LOSS_PCT` (default 2%)
- **DRY_RUN mode**: default on — logs orders without submitting
- **Fractional shares**: supported for longs; shorts use whole shares only
- **Trend filter**: OSB only buys while price is above its 200-day SMA

---

## Backtesting

```bash
python -m backtest.main --days 365          # OSB, 1-min bars
python -m backtest.osb --help              # OSB parameter grid search
```

---

## Configuration

All parameters are configurable via `.env` (see `.env.example`). Key settings:

| Variable | Default | Purpose |
|---|---|---|
| `DRY_RUN` | `true` | Simulate orders without submitting |
| `PAPER_TRADING` | `true` | Use paper trading API endpoint |
| `MAX_DAILY_LOSS_PCT` | `0.02` | Kill switch threshold |
| `SENTIMENT_ENABLED` | `true` | Enable dynamic regime detection |
| `OSB_RSI_ENTRY` | `25` | Oversold bounce RSI entry threshold |

---

## Architecture

```
main.py                         # APScheduler + signal loop
├── algo/                       # strategy implementations
│   └── oversold_bounce_strategy
├── services/
│   ├── data_service            # Alpaca bar fetching
│   ├── risk_service            # signal validation, sizing, regime multiplier
│   ├── execution_service       # order submission (DRY_RUN aware)
│   ├── portfolio_service       # cash/P&L tracking, round-trip trade logging
│   └── sentiment_service       # daily regime detection from market data
├── core/
│   ├── models                  # Bar, Signal, Order, OpenPosition, Portfolio
│   ├── event_bus               # pub/sub between services
│   └── state                   # shared state (regime, positions, P&L)
├── db/
│   └── repository              # SQLite trade history with metadata
├── backtest/                   # OSB replay (main.py) and grid search (osb.py)
├── Dockerfile
└── docker-compose.yml
```

**Signal flow**: Strategy `on_bars()` -> Signal -> RiskService (validates, sizes,
applies regime multiplier) -> ExecutionService submits order -> PortfolioService
records fill with round-trip tracking and signal metadata.
