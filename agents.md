# Architecture

## Paradigm

**Execution is purely algorithmic.** Trade decisions are made by deterministic strategies based on pre-set signal conditions. No AI is involved in the execution path.

**AI agents are advisory only.** Two Claude-powered agents run on a schedule and provide analysis, but they never touch execution, state, or orders.

```
Data → [OversoldBounceStrategy → Signal?]
     → [RiskService      → validate + size]
     → [ExecutionService → submit order]
     → [PortfolioService → record + persist]

09:00 ET:  MarketResearchAgent  → Claude morning briefing (read-only)
16:00 ET:  DailyReviewAgent     → Claude trade analysis (read-only)
```

---

## Strategies (`algo/`)

One strategy trades **SPY**: Oversold Bounce.

### OversoldBounceStrategy
**File**: `algo/oversold_bounce_strategy.py`  |  **Fires**: 15:50 ET

Swing trade (holds overnight): buys when RSI(`OSB_RSI_PERIOD`) drops below
`OSB_RSI_ENTRY` while price is above the `OSB_MA_PERIOD`-day SMA.

- **Exit**: RSI recovers above `OSB_RSI_EXIT`, or after `OSB_MAX_HOLD_DAYS` trading days

**Shared strategy interface**:
- `on_bars(bars, open_position) → Signal | None`
- `check_exit(bars, pos) → reason_str | None`

---

## Services (`services/`)

Thin deterministic classes — no AI, no agent framework.

### DataService
**File**: `services/data_service.py`

Fetches latest 1-minute bars from Alpaca. Single API call per tick for the symbol
list. Deduplicates bars by timestamp.

**Interface**: `fetch(symbols) → list[Bar]`

### RiskService
**File**: `services/risk_service.py`

Validates signals before execution. Checks: kill switch, market hours, existing
open position, daily loss limit. Computes share qty from risk-based sizing (`RISK_PER_TRADE_PCT`, `MAX_POSITION_PCT`).

**Interface**: `check_signal(signal) → (True, approved_signal) | (False, reason)`

### ExecutionService
**File**: `services/execution_service.py`

Submits single-leg market orders. Supports DRY_RUN mode.

**Interface**:
- `execute_entry(signal, bars) → Order | None`
- `execute_exit(pos, bars, reason) → Order | None`

### PortfolioService
**File**: `services/portfolio_service.py`

Tracks cash, open position, and P&L. Persists fills and portfolio snapshots to SQLite.

**Interface**:
- `on_fill(order, signal) → OpenPosition`
- `on_exit(order, pos, reason)`
- `sync()` — persist snapshot (once per tick)

---

## Advisory Agents (`agents/`)

Claude-powered, scheduled, never execute trades.

### MarketResearchAgent
**File**: `agents/market_research_agent.py`  |  **Runs**: 9:00 AM ET

Fetches sector ETF data and VIXY from Alpaca. Asks Claude for a per-strategy
verdict (FAVORABLE / CAUTIOUS / UNFAVORABLE) for today's conditions.

### DailyReviewAgent
**File**: `agents/daily_review_agent.py`  |  **Runs**: 4:00 PM ET

Fetches today's trades and completed round-trips from the DB. Sends to Claude for
analysis: win rate, P&L, anomalies, parameter suggestions.

---

## Data Models (`core/models.py`)

```python
@dataclass
class Signal:
    symbol: str
    direction: Literal["long", "short"]
    strength: float            # 0.0–1.0
    strategy: str              # "oversold_bounce"
    entry_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    timestamp: datetime
    metadata: dict             # qty attached by RiskService

@dataclass
class OpenPosition:
    symbol: str
    direction: Literal["long", "short"]
    qty: Decimal
    entry_price: Decimal
    stop_loss: Decimal
    take_profit: Decimal
    opened_at: datetime
    strategy: str
    trade_id: str              # links entry + exit in DB
```

---

## Shared State (`core/state.py`)

```python
class SharedState:
    portfolio: Portfolio           # cash, realized P&L, daily P&L
    open_position: OpenPosition | None   # None = flat; set during a live trade
    killed: bool                   # kill switch — all services check this
```
