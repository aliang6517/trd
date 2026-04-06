# TRD — Multi-Strategy SPY Trading Bot

Local python trading with multiple algorithmic strategies. Backtested to ~29% return for the last 365 days. Model parameters were not fitted to maximize backtested returns. Params can be freely adjusted in the environment file. Strategies here are ones that I found to be feasible for 1-minute bars. Tiktok quants have told me MACD is a useless lagging indicator so we use it only for trend analysis.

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

### Intraday (1-minute bars, exit same day)

| Strategy | Entry Window | Core Idea |
|---|---|---|
| **Gap Fill** | 9:30 ET | Fade opening gaps toward yesterday's close |
| **ORB** | After first 15 min | Breakout past the opening range with volume confirmation |
| **Momentum** | 10:00 ET | Ride material morning moves through midday |
| **Midday Reversal** | 12:00–13:00 ET | Fade exhausted intraday moves during low-volume lunch window |
| **VWAP Reversion** | 10:00–15:00 ET | Mean-revert when price deviates >1.5 sigma from session VWAP |
| **VWAP Trend Following** | 10:30–14:30 ET | Ride sustained VWAP slope with trend, exit on exhaustion |
| **PM Momentum** | 15:00 ET | Morning move predicts last-hour direction (ETF rebalancing flows) |

### Swing (multi-day hold)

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
- **VWAP strategies**: sigma thresholds flip — bearish regime makes it easier to short and harder to go long
- **Crisis mode**: longs are blocked entirely by the risk service

---

## Risk Management

- **Strength-scaled sizing**: `effective_pct = position_size_pct x max(strength, 0.5)`
- **Regime multiplier**: position size scales down in bearish/crisis regimes
- **Daily loss limit**: kill switch at `MAX_DAILY_LOSS_PCT` (default 2%)
- **DRY_RUN mode**: default on — logs orders without submitting
- **Fractional shares**: supported for longs; shorts use whole shares only
- **20-session trend filter**: most strategies skip signals against the prevailing trend
- **Trend day filter**: MDR skips when morning move exceeds 2.5% (strong directional day)

---

## Backtesting

```bash
python backtest.py --days 60 --pos 0.25     # all strategies, 1-min bars
python backtest_osb.py                       # OSB parameter grid search (864 combos)
python backtest_mdr.py                       # MDR parameter grid search (3,840 combos)
```

---

## Configuration

All parameters are configurable via `.env` (see `.env.example`). Key settings:

| Variable | Default | Purpose |
|---|---|---|
| `DRY_RUN` | `true` | Simulate orders without submitting |
| `PAPER_TRADING` | `true` | Use paper trading API endpoint |
| `POSITION_SIZE_PCT` | `0.20` | Max position as % of cash |
| `MAX_DAILY_LOSS_PCT` | `0.02` | Kill switch threshold |
| `SENTIMENT_ENABLED` | `true` | Enable dynamic regime detection |
| `VWAP_SIGMA` | `1.5` | VWAP long entry threshold |
| `OSB_RSI_ENTRY` | `25` | Oversold bounce RSI entry threshold |

---

## Architecture

```
main.py                         # APScheduler + signal loop
├── algo/                       # strategy implementations
│   ├── gap_fill_strategy
│   ├── orb_strategy
│   ├── momentum_strategy
│   ├── midday_reversal_strategy
│   ├── vwap_reversion_strategy
│   ├── vwap_trend_strategy
│   ├── pm_momentum_strategy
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
├── backtest.py                 # intraday 1-min bar replay
├── backtest_osb.py             # OSB parameter optimizer
├── backtest_mdr.py             # MDR parameter optimizer
├── Dockerfile
└── docker-compose.yml
```

**Signal flow**: Strategy `on_bars()` -> Signal -> RiskService (validates, sizes,
applies regime multiplier) -> ExecutionService submits order -> PortfolioService
records fill with round-trip tracking and signal metadata.
