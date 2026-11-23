"""SQLite-backed persistent memory. One file holds every namespace (ns = question_id or user name)."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import numpy as np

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
    valid_from TEXT, session_order INTEGER, superseded_by TEXT, superseded_at TEXT,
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
CREATE TABLE IF NOT EXISTS ingest_log (
    ns TEXT, n_sessions INTEGER, n_facts INTEGER, n_calls INTEGER,
    input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL
);
CREATE TABLE IF NOT EXISTS answers (
    answer_id TEXT PRIMARY KEY, ns TEXT, question TEXT, output_json TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_turns USING fts5(ns UNINDEXED, item_id UNINDEXED, text);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_facts USING fts5(ns UNINDEXED, item_id UNINDEXED, text);
"""

FACT_COLS = "fact_id, text, entity, attribute, value, valid_from, session_order, superseded_by, superseded_at"


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR-query of quoted terms."""
    terms = dict.fromkeys(w for w in re.findall(r"\w+", text.lower()) if len(w) > 1)
    return " OR ".join(f'"{w}"' for w in terms)


class Store:
    def __init__(self, path: str | Path = "memory.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)

    # ---- sessions and turns -------------------------------------------------------------------------------

    def session_count(self, ns: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM sessions WHERE ns = ?", (ns,)).fetchone()[0]

    def new_turns(self, ns: str, turns: list[Turn]) -> list[Turn]:
        """The subset of turns not stored yet."""
        existing = {r[0] for r in self.db.execute("SELECT turn_id FROM turns WHERE ns = ?", (ns,))}
        return [t for t in turns if t.turn_id not in existing]

    def add_turns(self, ns: str, turns: list[Turn]) -> None:
        """Insert raw turns and their sessions (idempotent per turn_id)."""
        new = self.new_turns(ns, turns)
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO sessions VALUES (?, ?, ?, ?)",
                sorted({(ns, t.session_alias, t.session_id, t.session_date) for t in new}),
            )
            self.db.executemany(
                "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?)",
                [(ns, t.turn_id, t.session_alias, t.idx, t.role, t.content) for t in new],
            )
            self.db.executemany("INSERT INTO fts_turns VALUES (?, ?, ?)", [(ns, t.turn_id, t.content) for t in new])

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

    # ---- facts --------------------------------------------------------------------------------------------

    def get_facts(self, ns: str) -> list[dict]:
        """All facts (current and superseded) in id order, each with its source turn ids."""
        cols = [c.strip() for c in FACT_COLS.split(",")]
        facts = [dict(zip(cols, r)) for r in self.db.execute(
            f"SELECT {FACT_COLS} FROM facts WHERE ns = ? ORDER BY CAST(substr(fact_id, 2) AS INTEGER)", (ns,))]
        sources: dict[str, list[str]] = {}
        for fid, tid in self.db.execute("SELECT fact_id, turn_id FROM fact_sources WHERE ns = ? ORDER BY rowid", (ns,)):
            sources.setdefault(fid, []).append(tid)
        for f in facts:
            f["source_turns"] = sources.get(f["fact_id"], [])
        return facts

    def add_facts(self, ns: str, facts: list[dict]) -> None:
        with self.db:
            self.db.executemany(
                f"INSERT INTO facts ({FACT_COLS}, ns) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?)",
                [(f["fact_id"], f["text"], f["entity"], f["attribute"], f["value"], f["valid_from"],
                  f["session_order"], ns) for f in facts],
            )
            self.db.executemany(
                "INSERT OR IGNORE INTO fact_sources VALUES (?, ?, ?)",
                [(ns, f["fact_id"], t) for f in facts for t in f["source_turns"]],
            )
            self.db.executemany("INSERT INTO fts_facts VALUES (?, ?, ?)", [(ns, f["fact_id"], f["text"]) for f in facts])

    def supersede(self, ns: str, pairs: list[tuple[str, str, str]]) -> None:
        """pairs of (old_id, new_id, new_date). The earliest update wins; history is never deleted."""
        with self.db:
            for old, new, date in sorted(pairs, key=lambda p: p[2]):
                self.db.execute(
                    "UPDATE facts SET superseded_by = ?, superseded_at = ? WHERE ns = ? AND fact_id = ? AND superseded_by IS NULL",
                    (new, date, ns, old),
                )

    # ---- vectors and keyword search -----------------------------------------------------------------------

    def add_embeddings(self, ns: str, item_type: str, ids: list[str], vecs: np.ndarray) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                [(ns, item_type, i, v.astype(np.float32).tobytes()) for i, v in zip(ids, vecs)],
            )

    def get_embeddings(self, ns: str, item_type: str) -> tuple[list[str], np.ndarray]:
        rows = self.db.execute(
            "SELECT item_id, vector FROM embeddings WHERE ns = ? AND item_type = ?", (ns, item_type)).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        return [r[0] for r in rows], np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])

    def bm25(self, ns: str, table: str, query: str, k: int) -> list[str]:
        """Top-k item ids by FTS5 BM25. table is 'fts_turns' or 'fts_facts'."""
        assert table in ("fts_turns", "fts_facts")
        q = fts_query(query)
        if not q:
            return []
        rows = self.db.execute(
            f"SELECT item_id FROM {table} WHERE {table} MATCH ? AND ns = ? ORDER BY bm25({table}) LIMIT ?", (q, ns, k))
        return [r[0] for r in rows]

    # ---- answers (for `mem inspect`) ----------------------------------------------------------------------

    def save_answer(self, answer_id: str, ns: str, question: str, out: dict) -> None:
        keep = {k: out[k] for k in ("answer", "claims", "abstain", "dropped_claims")}
        with self.db:
            self.db.execute("INSERT INTO answers VALUES (?, ?, ?, ?)", (answer_id, ns, question, json.dumps(keep)))

    def get_answer(self, answer_id: str) -> tuple[str, str, dict]:
        row = self.db.execute("SELECT ns, question, output_json FROM answers WHERE answer_id = ?", (answer_id,)).fetchone()
        if row is None:
            raise SystemExit(f"no answer with id {answer_id}")
        return row[0], row[1], json.loads(row[2])

    # ---- ingestion accounting -----------------------------------------------------------------------------

    def log_ingest(self, ns: str, n_sessions: int, n_facts: int, n_calls: int, input_tokens: int,
                   output_tokens: int, cost: float) -> None:
        with self.db:
            self.db.execute("INSERT INTO ingest_log VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (ns, n_sessions, n_facts, n_calls, input_tokens, output_tokens, cost))

    def ingest_usage(self, ns: str) -> dict:
        r = self.db.execute(
            "SELECT COALESCE(SUM(n_calls),0), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), "
            "COALESCE(SUM(cost_usd),0) FROM ingest_log WHERE ns = ?", (ns,)).fetchone()
        return dict(zip(("calls", "input_tokens", "output_tokens", "cost_usd"), r))
