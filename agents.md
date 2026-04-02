# Architecture

## Paradigm

**Execution is purely algorithmic.** Trade decisions are made by deterministic strategies based on pre-set signal conditions. No AI is involved in the execution path.

**AI agents are advisory only.** Two Claude-powered agents run on a schedule and provide analysis, but they never touch execution, state, or orders.

```
Data → [GapFillStrategy  → Signal?]
     → [ORBStrategy      → Signal?]   (first match wins — one position at a time)
     → [MomentumStrategy → Signal?]
     → [RiskService      → validate + size]
     → [ExecutionService → submit order]
     → [PortfolioService → record + persist]

09:00 ET:  MarketResearchAgent  → Claude morning briefing (read-only)
16:00 ET:  DailyReviewAgent     → Claude trade analysis (read-only)
```

---

## Strategies (`algo/`)

All three strategies trade **SPY** on 1-minute bars, one trade per session each.
They are tried in priority order; the first signal wins (one open position at a time).

### GapFillStrategy
**File**: `algo/gap_fill_strategy.py`  |  **Fires**: 9:30 ET (first bar)

When SPY opens with a gap from yesterday's close, the gap tends to fill within the
first half of the session. This strategy fades the gap.

- `gap_pct = (today_open - prev_close) / prev_close`
- Skip if `|gap_pct| < GAP_MIN_PCT` (too small) or `> GAP_MAX_PCT` (macro risk)
- Gap-up → SHORT; gap-down → LONG
- **Target**: prev_close (gap fills); **Stop**: gap extends by `GAP_STOP_MULT ×` initial size
- **Time exit**: `GAP_EXIT_HOUR` ET (default noon)

### ORBStrategy
**File**: `algo/orb_strategy.py`  |  **Fires**: after 9:45 ET (post-range)

Collects the first `ORB_RANGE_MINUTES` minutes as the opening range, then trades
breakouts above/below it.

- `range_high = max(high)`, `range_low = min(low)` over first N bars
- Close breaks above range_high → LONG; below range_low → SHORT
- Skip if range too tight (`< ORB_MIN_RANGE_PCT`) or too wide (`> ORB_MAX_RANGE_PCT`)
- **Stop**: opposite edge of range; **Target**: entry ± 1× range width (1:1 R/R)
- **Time exit**: `ORB_EXIT_HOUR:ORB_EXIT_MINUTE` ET (default 15:45)

### MomentumStrategy
**File**: `algo/momentum_strategy.py`  |  **Fires**: 10:00 ET exactly

At 10am, checks if SPY has moved materially from the open. If so, enters in the
direction of that morning move (continuation bias).

- `morning_move = (close_at_10am - session_open) / session_open`
- Skip if `|morning_move| < MOM_MIN_MOVE_PCT` or `> MOM_MAX_MOVE_PCT`
- **Stop**: session open price; **Target**: entry ± 2× morning move (2:1 R/R)
- **Time exit**: `MOM_EXIT_HOUR` ET (default 15:00)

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
open position, daily loss limit. Computes share qty from `POSITION_SIZE_PCT × cash`.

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
    strategy: str              # "gap_fill" | "orb" | "momentum"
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
