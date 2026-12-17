"""
SQLite persistence layer for trades and portfolio snapshots.
"""
import json
import sqlite3
from datetime import datetime, date, timezone
from decimal import Decimal
from pathlib import Path
from typing import Optional

from core.models import Order, Portfolio

DB_PATH = Path(__file__).parent.parent / "data" / "trading.db"


class Repository:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS trades (
                id          TEXT PRIMARY KEY,
                symbol      TEXT NOT NULL,
                side        TEXT NOT NULL,
                quantity    REAL NOT NULL,
                fill_price  REAL NOT NULL,
                filled_at   TEXT NOT NULL,
                broker_id   TEXT,
                trade_id    TEXT,
                strategy    TEXT,
                round_trip_id TEXT,
                metadata    TEXT
            );

            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       TEXT NOT NULL,
                cash            REAL NOT NULL,
                total_value     REAL NOT NULL,
                realized_pnl    REAL NOT NULL,
                daily_pnl       REAL NOT NULL
            );
        """)
        self._conn.commit()
        self._migrate()

    def _migrate(self) -> None:
        """Add columns that may not exist in older databases."""
        cur = self._conn.execute("PRAGMA table_info(trades)")
        columns = {row[1] for row in cur.fetchall()}
        if "round_trip_id" not in columns:
            self._conn.execute("ALTER TABLE trades ADD COLUMN round_trip_id TEXT")
            # Backfill: derive round_trip_id from trade_id (strip "_exit" suffix)
            self._conn.execute("""
                UPDATE trades SET round_trip_id = REPLACE(trade_id, '_exit', '')
                WHERE round_trip_id IS NULL AND trade_id IS NOT NULL
            """)
            self._conn.commit()
        if "metadata" not in columns:
            self._conn.execute("ALTER TABLE trades ADD COLUMN metadata TEXT")
            self._conn.commit()

    def save_trade(
        self,
        order: Order,
        fill_price: Decimal,
        trade_id: Optional[str] = None,
        strategy: Optional[str] = None,
        round_trip_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO trades
                (id, symbol, side, quantity, fill_price, filled_at, broker_id, trade_id, strategy, round_trip_id, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order.id,
                order.symbol,
                order.side,
                float(order.quantity),
                float(fill_price),
                (order.filled_at or datetime.now(timezone.utc)).isoformat(),
                order.broker_id,
                trade_id,
                strategy,
                round_trip_id,
                json.dumps(metadata) if metadata else None,
            ),
        )
        self._conn.commit()

    def save_portfolio_snapshot(self, portfolio: Portfolio, total_value: Optional[Decimal] = None) -> None:
        """total_value: mark-to-market equity if known; defaults to portfolio.total_value (cash)."""
        if total_value is None:
            total_value = portfolio.total_value
        self._conn.execute(
            """
            INSERT INTO portfolio_snapshots
                (timestamp, cash, total_value, realized_pnl, daily_pnl)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                portfolio.timestamp.isoformat(),
                float(portfolio.cash),
                float(total_value),
                float(portfolio.realized_pnl),
                float(portfolio.daily_pnl),
            ),
        )
        self._conn.commit()

    def get_open_entry_legs(self) -> list[dict]:
        """
        Entry legs whose round_trip_id has no exit leg yet (positions still open),
        oldest first. An entry leg is the row whose id equals its round_trip_id;
        exit legs share the round_trip_id but have a different id.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM trades e
            WHERE e.round_trip_id IS NOT NULL
              AND e.id = e.round_trip_id
              AND NOT EXISTS (
                  SELECT 1 FROM trades x
                  WHERE x.round_trip_id = e.round_trip_id AND x.id != e.id
              )
            ORDER BY e.filled_at ASC
            """
        )
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        for r in rows:
            r["metadata"] = json.loads(r["metadata"]) if r.get("metadata") else {}
        return rows

    def get_trades_today(self) -> list[dict]:
        """Returns all trades filled today (UTC date), oldest first."""
        today = date.today().isoformat()
        cur = self._conn.execute(
            "SELECT * FROM trades WHERE filled_at LIKE ? ORDER BY filled_at ASC",
            (f"{today}%",),
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def get_trades_summary_today(self) -> list[dict]:
        """
        Returns completed round-trips today, grouped by round_trip_id.
        Each group has an entry (BUY/SELL open) and exit (opposite close).
        Only includes round-trips with exactly 2 legs (entry + exit).
        """
        today = date.today().isoformat()
        cur = self._conn.execute(
            """
            SELECT round_trip_id,
                   strategy,
                   GROUP_CONCAT(symbol)      AS symbols,
                   GROUP_CONCAT(side)        AS sides,
                   GROUP_CONCAT(fill_price)  AS prices,
                   GROUP_CONCAT(quantity)    AS quantities,
                   MIN(filled_at)            AS entry_time,
                   MAX(filled_at)            AS exit_time,
                   COUNT(*)                  AS leg_count
            FROM trades
            WHERE filled_at LIKE ?
              AND round_trip_id IS NOT NULL
            GROUP BY round_trip_id
            HAVING leg_count = 2
            ORDER BY entry_time
            """,
            (f"{today}%",),
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
