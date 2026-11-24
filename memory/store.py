"""SQLite-backed persistent memory. One file holds every namespace (ns = question_id or user name)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from memory.data import Turn
from memory.llm import connect

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    ns TEXT, session_alias TEXT, session_idx INTEGER, session_id TEXT, session_date TEXT,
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
    ns TEXT, n_sessions INTEGER, n_facts INTEGER, calls INTEGER,
    input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, extract_failed INTEGER
);
CREATE TABLE IF NOT EXISTS answers (
    answer_id TEXT PRIMARY KEY, ns TEXT, question TEXT, output_json TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_turn USING fts5(ns, item_id UNINDEXED, text);
CREATE VIRTUAL TABLE IF NOT EXISTS fts_fact USING fts5(ns, item_id UNINDEXED, text);
"""

FACT_COLS = ("fact_id", "text", "entity", "attribute", "value", "valid_from", "session_order",
             "superseded_by", "superseded_at")
STOPWORDS = set("""a an the and or but if of to in on at for with from by about as is are was were be been am do does
did have has had i me my mine you your we our it its this that these those what which who whom when where why how
can could would should will shall may might must any some all there here than then so not no yes just""".split())


def fts_query(ns: str, text: str) -> str:
    """FTS5 query: rows of this namespace matching any non-stopword term of text ('' if none)."""
    terms = dict.fromkeys(w for w in re.findall(r"\w+", text.lower()) if len(w) > 1 and w not in STOPWORDS)
    if not terms:
        return ""
    quote = lambda s: '"' + s.replace('"', '""') + '"'
    return f"ns : {quote(ns)} AND text : ({' OR '.join(quote(w) for w in terms)})"


SCHEMA_VERSION = 3


class Store:
    def __init__(self, path: str | Path = "memory.db"):
        self.db = connect(path)
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        has_tables = self.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'sessions'").fetchone()
        if has_tables and version != SCHEMA_VERSION:
            raise SystemExit(f"{path} has schema v{version}, expected v{SCHEMA_VERSION}; delete it and re-ingest")
        self.db.executescript(SCHEMA)
        self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    # ---- reads --------------------------------------------------------------------------------------------

    def session_count(self, ns: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM sessions WHERE ns = ?", (ns,)).fetchone()[0]

    def latest_session_date(self, ns: str) -> str | None:
        return self.db.execute("SELECT MAX(session_date) FROM sessions WHERE ns = ?", (ns,)).fetchone()[0]

    def known_session_ids(self, ns: str) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT session_id FROM sessions WHERE ns = ?", (ns,))}

    def new_turns(self, ns: str, turns: list[Turn]) -> list[Turn]:
        """The subset of turns not stored yet."""
        existing = {r[0] for r in self.db.execute("SELECT turn_id FROM turns WHERE ns = ?", (ns,))}
        return [t for t in turns if t.turn_id not in existing]

    def get_turns(self, ns: str) -> list[Turn]:
        """All turns of a namespace in chronological order."""
        rows = self.db.execute(
            """SELECT t.turn_id, t.session_alias, s.session_idx, s.session_id, s.session_date, t.idx, t.role, t.content
               FROM turns t JOIN sessions s USING (ns, session_alias) WHERE t.ns = ?
               ORDER BY s.session_idx, t.idx""",
            (ns,),
        ).fetchall()
        return [Turn(*r) for r in rows]

    def session_ids(self, ns: str) -> dict[str, str]:
        """session alias -> original session id."""
        return dict(self.db.execute("SELECT session_alias, session_id FROM sessions WHERE ns = ?", (ns,)).fetchall())

    def get_facts(self, ns: str) -> list[dict]:
        """All facts (current and superseded) in insertion order, each with its source turn ids."""
        facts = [dict(zip(FACT_COLS, r)) for r in self.db.execute(
            f"SELECT {', '.join(FACT_COLS)} FROM facts WHERE ns = ? ORDER BY rowid", (ns,))]
        sources: dict[str, list[str]] = {}
        for fid, tid in self.db.execute("SELECT fact_id, turn_id FROM fact_sources WHERE ns = ? ORDER BY rowid", (ns,)):
            sources.setdefault(fid, []).append(tid)
        for f in facts:
            f["source_turns"] = sources.get(f["fact_id"], [])
        return facts

    def get_embeddings(self, ns: str, kind: str) -> tuple[list[str], np.ndarray]:
        rows = self.db.execute(
            "SELECT item_id, vector FROM embeddings WHERE ns = ? AND item_type = ?", (ns, kind)).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        return [r[0] for r in rows], np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])

    def bm25(self, ns: str, kind: str, query: str, k: int) -> list[str]:
        """Top-k ids of kind 'turn' or 'fact' by FTS5 BM25 within the namespace."""
        table = {"turn": "fts_turn", "fact": "fts_fact"}[kind]
        q = fts_query(ns, query)
        if not q:
            return []
        rows = self.db.execute(
            f"SELECT item_id FROM {table} WHERE {table} MATCH ? AND ns = ? ORDER BY bm25({table}) LIMIT ?", (q, ns, k))
        return [r[0] for r in rows]

    def ingest_usage(self, ns: str) -> dict:
        r = self.db.execute(
            "SELECT COALESCE(SUM(calls),0), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), "
            "COALESCE(SUM(cost_usd),0), COALESCE(SUM(extract_failed),0) FROM ingest_log WHERE ns = ?", (ns,)).fetchone()
        return dict(zip(("calls", "input_tokens", "output_tokens", "cost_usd", "extract_failed"), r))

    # ---- writes -------------------------------------------------------------------------------------------

    def commit_ingest(self, ns: str, turns: list[Turn], facts: list[dict], turn_vecs: np.ndarray,
                      fact_vecs: np.ndarray, supersessions: list[tuple[str, str, str]], usage: dict) -> None:
        """Write one ingestion batch in a single transaction.
        supersessions = [(old_id, new_id, new_date)]; the earliest update wins and history is kept."""
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO sessions VALUES (?, ?, ?, ?, ?)",
                sorted({(ns, t.session_alias, t.session_idx, t.session_id, t.session_date) for t in turns}),
            )
            self.db.executemany("INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?)",
                                [(ns, t.turn_id, t.session_alias, t.idx, t.role, t.content) for t in turns])
            self.db.executemany("INSERT INTO fts_turn VALUES (?, ?, ?)", [(ns, t.turn_id, t.content) for t in turns])
            self.db.executemany(
                f"INSERT INTO facts (ns, {', '.join(FACT_COLS)}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                [(ns, f["fact_id"], f["text"], f["entity"], f["attribute"], f["value"], f["valid_from"],
                  f["session_order"]) for f in facts],
            )
            self.db.executemany("INSERT OR IGNORE INTO fact_sources VALUES (?, ?, ?)",
                                [(ns, f["fact_id"], t) for f in facts for t in f["source_turns"]])
            self.db.executemany("INSERT INTO fts_fact VALUES (?, ?, ?)", [(ns, f["fact_id"], f["text"]) for f in facts])
            self.db.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                [(ns, "turn", t.turn_id, v.tobytes()) for t, v in zip(turns, turn_vecs)]
                + [(ns, "fact", f["fact_id"], v.tobytes()) for f, v in zip(facts, fact_vecs)],
            )
            self.db.executemany(
                "UPDATE facts SET superseded_by = ?, superseded_at = ? WHERE ns = ? AND fact_id = ? AND superseded_by IS NULL",
                [(new, date, ns, old) for old, new, date in sorted(supersessions, key=lambda p: p[2])],
            )
            self.db.execute("INSERT INTO ingest_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (ns, len({t.session_alias for t in turns}), len(facts), usage["calls"],
                             usage["input_tokens"], usage["output_tokens"], usage["cost_usd"],
                             usage.get("extract_failed", 0)))

    def save_answer(self, answer_id: str, ns: str, question: str, out: dict) -> None:
        keep = {k: out[k] for k in ("answer", "claims", "abstain", "dropped_claims")}
        with self.db:
            self.db.execute("INSERT INTO answers VALUES (?, ?, ?, ?)", (answer_id, ns, question, json.dumps(keep)))

    def get_answer(self, answer_id: str) -> tuple[str, str, dict]:
        row = self.db.execute("SELECT ns, question, output_json FROM answers WHERE answer_id = ?", (answer_id,)).fetchone()
        if row is None:
            raise SystemExit(f"no answer with id {answer_id}")
        return row[0], row[1], json.loads(row[2])
