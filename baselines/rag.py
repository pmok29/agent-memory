"""RAG baseline: dense retrieval over raw turns (same embedder), top-k packed into the same token budget."""
from __future__ import annotations

from memory.answer import answer, cited_turn_ids
from memory.data import iter_turns
from memory.retrieve import dense_top, pack


async def run(item: dict, ctx) -> dict:
    r = ctx.cfg["retrieval"]
    turns = list(iter_turns(item))
    vecs = await ctx.embedder.encode([t.content for t in turns])
    qvec = (await ctx.embedder.encode([item["question"]]))[0]
    top = dense_top([t.turn_id for t in turns], vecs, qvec, r["rag_top_k"])
    ret = pack([], [], {t.turn_id: t for t in turns}, [("turn", i) for i in top], r["budget_tokens"],
               neighbors=0, show_superseded=False)
    out, res = await answer(ctx.llm, ctx.cfg["models"], item["question"], item["question_date"], ret.context)
    valid, invalid = cited_turn_ids(out["claims"], {t.turn_id for t in turns})
    return {**out, "cited_turns": valid, "invalid_citations": invalid, "llm": [res], "context_tokens": ret.tokens}
