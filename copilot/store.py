"""The household's memory, kept across sessions in SQLite.

* watchlist  -- teams the family follows
* predictions -- who predicted what, how sure they were, and the outcome once
  the match is over (settled automatically)
* reminders   -- "tell me before/at half-time of ..."
* settings    -- the demo clock and the household's leagues
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS watchlist (team TEXT PRIMARY KEY, added_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    member TEXT NOT NULL,
    match_id TEXT NOT NULL,
    pick TEXT NOT NULL,              -- home | draw | away | over_2_5 | under_2_5
    confidence REAL NOT NULL,        -- the member's own probability, (0, 1)
    market_probability REAL NOT NULL,-- fair market probability of that pick when it was made
    created_at TEXT NOT NULL,
    outcome INTEGER,                 -- NULL = pending, 1 = right, 0 = wrong
    UNIQUE (member, match_id, pick)
);
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id TEXT NOT NULL,
    remind_at TEXT NOT NULL,
    note TEXT NOT NULL,
    delivered INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- demo clock ---
    def get_now(self) -> Optional[datetime]:
        with self._conn() as c:
            row = c.execute("SELECT value FROM settings WHERE key = 'demo_now'").fetchone()
        return datetime.fromisoformat(row["value"]) if row else None

    def set_now(self, now: datetime) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('demo_now', ?)", (now.isoformat(),))

    # --- household leagues (empty = every league) ---
    def get_leagues(self) -> list[str]:
        with self._conn() as c:
            row = c.execute("SELECT value FROM settings WHERE key = 'leagues'").fetchone()
        return json.loads(row["value"]) if row else []

    def set_leagues(self, leagues: list[str]) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('leagues', ?)", (json.dumps(leagues),))

    # --- watchlist ---
    def watch(self, team: str, now: datetime) -> bool:
        with self._conn() as c:
            return c.execute("INSERT OR IGNORE INTO watchlist VALUES (?, ?)", (team, now.isoformat())).rowcount == 1

    def unwatch(self, team: str) -> bool:
        with self._conn() as c:
            return c.execute("DELETE FROM watchlist WHERE team = ?", (team,)).rowcount == 1

    def watchlist(self) -> list[str]:
        with self._conn() as c:
            return [r["team"] for r in c.execute("SELECT team FROM watchlist ORDER BY added_at")]

    # --- predictions ---
    def add_prediction(self, member: str, match_id: str, pick: str, confidence: float,
                       market_probability: float, now: datetime) -> bool:
        with self._conn() as c:
            cur = c.execute(
                "INSERT OR REPLACE INTO predictions (member, match_id, pick, confidence, market_probability, "
                "created_at, outcome) VALUES (?, ?, ?, ?, ?, ?, NULL)",
                (member, match_id, pick, confidence, market_probability, now.isoformat()))
            return cur.rowcount == 1

    def predictions(self, member: Optional[str] = None) -> list[sqlite3.Row]:
        with self._conn() as c:
            if member:
                return list(c.execute("SELECT * FROM predictions WHERE lower(member) = lower(?) ORDER BY id", (member,)))
            return list(c.execute("SELECT * FROM predictions ORDER BY id"))

    def settle(self, prediction_id: int, outcome: bool) -> None:
        with self._conn() as c:
            c.execute("UPDATE predictions SET outcome = ? WHERE id = ?", (int(outcome), prediction_id))

    # --- reminders ---
    def add_reminder(self, match_id: str, remind_at: datetime, note: str) -> int:
        with self._conn() as c:
            return c.execute("INSERT INTO reminders (match_id, remind_at, note) VALUES (?, ?, ?)",
                             (match_id, remind_at.isoformat(), note)).lastrowid

    def due_reminders(self, now: datetime) -> list[sqlite3.Row]:
        with self._conn() as c:
            rows = list(c.execute("SELECT * FROM reminders WHERE delivered = 0 AND remind_at <= ? ORDER BY remind_at",
                                  (now.isoformat(),)))
            c.executemany("UPDATE reminders SET delivered = 1 WHERE id = ?", [(r["id"],) for r in rows])
            return rows

    def pending_reminders(self) -> list[sqlite3.Row]:
        with self._conn() as c:
            return list(c.execute("SELECT * FROM reminders WHERE delivered = 0 ORDER BY remind_at"))

    def reset(self) -> None:
        with self._conn() as c:
            c.executescript("DELETE FROM watchlist; DELETE FROM predictions; DELETE FROM reminders; DELETE FROM settings;")
