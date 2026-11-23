"""SQLite-backed persistent memory. One file holds every namespace (ns = question_id or user name)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from memory.data import Turn

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    ns TEXT, session_alias TEXT, session_id TEXT, session_date TEXT,
    PRIMARY KEY (ns, session_alias)
);
CREATE TABLE IF NOT EXISTS turns (
    ns TEXT, turn_id TEXT, session_alias TEXT, idx INTEGER, role TEXT, content TEXT,
    PRIMARY KEY (ns, turn_id)
);
CREATE TABLE IF NOT EXISTS facts (
    ns TEXT, fact_id TEXT, text TEXT, entity TEXT, attribute TEXT, value TEXT,
    valid_from TEXT, superseded_by TEXT, superseded_at TEXT,
    PRIMARY KEY (ns, fact_id)
);
CREATE TABLE IF NOT EXISTS fact_sources (
    ns TEXT, fact_id TEXT, turn_id TEXT,
    PRIMARY KEY (ns, fact_id, turn_id)
);
CREATE TABLE IF NOT EXISTS embeddings (
    ns TEXT, item_type TEXT, item_id TEXT, vector BLOB,
    PRIMARY KEY (ns, item_type, item_id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_turns USING fts5(ns UNINDEXED, turn_id UNINDEXED, content);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_facts USING fts5(ns UNINDEXED, fact_id UNINDEXED, text);
"""


class Store:
    def __init__(self, path: str | Path = "memory.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)

    def has_ns(self, ns: str) -> bool:
        return self.db.execute("SELECT 1 FROM sessions WHERE ns = ? LIMIT 1", (ns,)).fetchone() is not None

    def add_turns(self, ns: str, turns: list[Turn]) -> None:
        """Insert raw turns and their sessions. Idempotent per (ns, turn_id)."""
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO sessions VALUES (?, ?, ?, ?)",
                {(ns, t.session_alias, t.session_id, t.session_date) for t in turns},
            )
            new = [t for t in turns if self.db.execute(
                "SELECT 1 FROM turns WHERE ns = ? AND turn_id = ?", (ns, t.turn_id)).fetchone() is None]
            self.db.executemany(
                "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?)",
                [(ns, t.turn_id, t.session_alias, t.idx, t.role, t.content) for t in new],
            )
            self.db.executemany(
                "INSERT INTO fts_turns VALUES (?, ?, ?)", [(ns, t.turn_id, t.content) for t in new]
            )

    def get_turns(self, ns: str, turn_ids: list[str] | None = None) -> list[Turn]:
        """Turns in chronological order, optionally filtered to turn_ids."""
        rows = self.db.execute(
            """SELECT t.turn_id, t.session_alias, s.session_id, s.session_date, t.idx, t.role, t.content
               FROM turns t JOIN sessions s USING (ns, session_alias) WHERE t.ns = ?
               ORDER BY CAST(substr(t.session_alias, 2) AS INTEGER), t.idx""",
            (ns,),
        ).fetchall()
        turns = [Turn(*r, has_answer=False) for r in rows]
        if turn_ids is None:
            return turns
        wanted = set(turn_ids)
        return [t for t in turns if t.turn_id in wanted]

    def session_ids(self, ns: str) -> dict[str, str]:
        """session alias -> original session id."""
        return dict(self.db.execute("SELECT session_alias, session_id FROM sessions WHERE ns = ?", (ns,)).fetchall())
