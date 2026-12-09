"""OURS: per-question namespace -> ingest (once, persisted) -> hybrid retrieve -> cited answer -> validator."""
from __future__ import annotations

import hashlib
import json

from memory.answer import answer, cited_turn_ids
from memory.data import iter_turns
from memory.ingest import ingest
from memory.llm import LLM
from memory.retrieve import retrieve
from memory.validate import validate


# Bump on any change to how LLM output becomes stored memory (fact parsing, supersession parsing, id minting),
# so a changed pipeline never reuses an old store. 2 = supersession accepts fact text as well as ids (EVAL.md).
# Version 1 adds nothing to the key, so the v1 store hash is unchanged (rebuilding v1 itself needs commit b5891c5).
STORE_VERSION = 2


def ingest_hash(cfg: dict) -> str:
    """Hash of everything that shapes stored memory. Changing any of it gives a fresh store, so tuning runs never
    silently reuse facts or supersessions built with other settings."""
    from memory import extract, supersede
    key = [cfg["models"]["extract"], cfg["models"]["thinking"], cfg["embedder"], cfg["supersede"],
           extract.SYSTEM, extract.SCHEMA, extract.MAX_TOKENS, supersede.SYSTEM, supersede.SCHEMA, supersede.MAX_CANDIDATES]
    if STORE_VERSION > 1:
        key.append(STORE_VERSION)
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


class Ctx:
    """Shared dependencies for a run. store and embedder are built on first use unless passed in (tests, CLI)."""

    def __init__(self, cfg: dict, llm: LLM | None = None, store=None, embedder=None):
        self.cfg = cfg
        self.llm = llm or LLM.from_config(cfg)
        self._store, self._embedder = store, embedder

    @property
    def store(self):
        if self._store is None:
            from memory.store import Store
            self._store = Store(self.cfg["store_path"].format(ingest_hash=ingest_hash(self.cfg)))
        return self._store

    @property
    def embedder(self):
        if self._embedder is None:
            from memory.embed import Embedder  # loads torch; only systems that need it pay for it
            self._embedder = Embedder(self.cfg["embedder"])
        return self._embedder


async def answer_question(ctx: Ctx, ns: str, question: str, question_date: str) -> tuple[dict, dict]:
    """Retrieve from an ingested namespace and answer with validated citations.
    Returns (output, fact_sources) where fact_sources maps shown fact ids to their source turns."""
    ret = await retrieve(ctx.store, ctx.embedder, ns, question, ctx.cfg)
    raw, res = await answer(ctx.llm, ctx.cfg["models"], question, question_date, ret.context)
    out, dropped = validate(raw, ret.allowed_ids) if ctx.cfg["ours"]["validator"] else (raw, [])
    return {**out, "raw_answer": raw["answer"], "dropped_claims": dropped, "n_raw_claims": len(raw["claims"]),
            "context_tokens": ret.tokens, "llm": [res]}, ret.fact_sources


async def run(item: dict, ctx: Ctx) -> dict:
    ns = item["question_id"]
    turns = iter_turns(item)
    await ingest(ctx.store, ctx.llm, ctx.embedder, ns, turns, ctx.cfg)  # no-op once ingested
    out, fact_sources = await answer_question(ctx, ns, item["question"], item["question_date"])
    valid, invalid = cited_turn_ids(out["claims"], {t.turn_id for t in turns}, fact_sources)
    return {**out, "cited_turns": valid, "invalid_citations": invalid, "ingest": ctx.store.ingest_usage(ns)}
