"""FC baseline: the whole haystack in the prompt, chronologically, with citation ids on every turn."""
from __future__ import annotations

from memory.answer import answer, cited_turn_ids, format_turns
from memory.data import iter_turns


async def run(item: dict, ctx) -> dict:
    context = format_turns(list(iter_turns(item)))
    out, res = await answer(ctx.llm, ctx.cfg["models"]["answer"], item["question"], item["question_date"], context)
    return {**out, "cited_turns": cited_turn_ids(out["claims"]), "llm": [res]}
