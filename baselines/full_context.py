"""FC baseline: the whole haystack in the prompt, chronologically, with citation ids on every turn."""
from __future__ import annotations

from memory.answer import answer, cited_turn_ids, format_turns
from memory.data import iter_turns


async def run(item: dict, ctx) -> dict:
    turns = list(iter_turns(item))
    out, res = await answer(ctx.llm, ctx.cfg["models"], item["question"], item["question_date"], format_turns(turns))
    valid, invalid = cited_turn_ids(out["claims"], {t.turn_id for t in turns})
    return {**out, "cited_turns": valid, "invalid_citations": invalid, "llm": [res]}
