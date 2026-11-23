"""OURS: per-question namespace -> ingest (once, persisted) -> hybrid retrieve -> cited answer -> validator."""
from __future__ import annotations

from memory.answer import answer, cited_turn_ids
from memory.data import iter_turns
from memory.ingest import ingest
from memory.retrieve import retrieve
from memory.validate import validate


async def run(item: dict, ctx) -> dict:
    ns = item["question_id"]
    await ingest(ctx.store, ctx.llm, ctx.embedder, ns, list(iter_turns(item)), ctx.cfg)  # no-op once ingested
    ret = await retrieve(ctx.store, ctx.embedder, ns, item["question"], ctx.cfg)
    raw, res = await answer(ctx.llm, ctx.cfg["models"], item["question"], item["question_date"], ret.context)
    allowed = set(ret.fact_ids) | set(ret.turn_ids)
    out, dropped = validate(raw, allowed) if ctx.cfg["ours"]["validator"] else (raw, [])
    valid, invalid = cited_turn_ids(out["claims"], {t.turn_id for t in iter_turns(item)}, ret.fact_sources)
    n_claims = len(raw["claims"])
    return {
        **out, "cited_turns": valid, "invalid_citations": invalid, "llm": [res],
        "raw_answer": raw["answer"], "dropped_claims": dropped, "n_raw_claims": n_claims,
        "context_tokens": ret.tokens, "ingest": ctx.store.ingest_usage(ns),
    }
