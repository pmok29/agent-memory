"""OURS: per-question namespace -> ingest (once, persisted) -> hybrid retrieve -> cited answer -> validator."""
from __future__ import annotations

from memory.answer import answer, cited_turn_ids
from memory.data import iter_turns
from memory.ingest import ingest
from memory.retrieve import retrieve
from memory.validate import validate


async def answer_question(ctx, ns: str, question: str, question_date: str) -> dict:
    """Retrieve from an already-ingested namespace and answer with validated citations."""
    ret = await retrieve(ctx.store, ctx.embedder, ns, question, ctx.cfg)
    raw, res = await answer(ctx.llm, ctx.cfg["models"], question, question_date, ret.context)
    out, dropped = validate(raw, set(ret.fact_ids) | set(ret.turn_ids)) if ctx.cfg["ours"]["validator"] else (raw, [])
    return {**out, "raw_answer": raw["answer"], "dropped_claims": dropped, "n_raw_claims": len(raw["claims"]),
            "context_tokens": ret.tokens, "fact_sources": ret.fact_sources, "llm": [res]}


async def run(item: dict, ctx) -> dict:
    ns = item["question_id"]
    turns = list(iter_turns(item))
    await ingest(ctx.store, ctx.llm, ctx.embedder, ns, turns, ctx.cfg)  # no-op once ingested
    out = await answer_question(ctx, ns, item["question"], item["question_date"])
    valid, invalid = cited_turn_ids(out["claims"], {t.turn_id for t in turns}, out.pop("fact_sources"))
    return {**out, "cited_turns": valid, "invalid_citations": invalid, "ingest": ctx.store.ingest_usage(ns)}
