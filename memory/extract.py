"""Per-session fact extraction.

The prompt contains only the session's own turns (local ids T0..Tn): no date, namespace or session alias.
The same session therefore hits the LLM cache in every haystack it appears in. Dates and global turn ids
are attached afterwards.
"""
from __future__ import annotations

from memory.data import Turn
from memory.llm import LLM, LLMResult

SYSTEM = """You extract long-term memories from one conversation between a user and an AI assistant.

Return atomic, self-contained facts worth remembering for future conversations:
- Facts about the user: identity, relationships, pets, possessions, jobs, places, events, plans, purchases,
  habits, preferences, opinions, numbers and dates they mention.
- Specific things the assistant told the user that the user might later ask about (recommendations, names,
  lists, numbers, instructions). Prefix these with "The assistant said/recommended ...".

Each fact must make sense on its own: resolve pronouns ("my sister" -> "the user's sister"), keep exact names,
numbers and quantities, and keep relative time words as said ("last week", "two years ago") since the date is
added later. Skip generic chit-chat and general knowledge the user did not personally care about.

For each fact give:
- entity: who/what the fact is about, lowercase, e.g. "user", "user's dog", "user's car"
- attribute: the property, lowercase snake_case, e.g. "name", "home_city", "job_title", "favorite_cuisine"
- value: the value as a short string
- source_turns: the T-numbers of the turns that state the fact (integers)
If nothing is worth remembering, return an empty list."""

SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "entity": {"type": "string"},
                    "attribute": {"type": "string"},
                    "value": {"type": "string"},
                    "source_turns": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "entity", "attribute", "value", "source_turns"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["facts"],
    "additionalProperties": False,
}


async def extract_session(llm: LLM, models: dict, turns: list[Turn]) -> tuple[list[dict], LLMResult]:
    """Facts for one session; source_turns are mapped to global turn ids and invalid indexes dropped."""
    convo = "\n".join(f"[T{t.idx}] {t.role}: {t.content}" for t in turns)
    res = await llm.complete(models["extract"], f"<conversation>\n{convo}\n</conversation>",
                             system=SYSTEM, schema=SCHEMA, thinking=models["thinking"])
    by_idx = {t.idx: t.turn_id for t in turns}
    facts = []
    for f in res.json()["facts"]:
        sources = list(dict.fromkeys(by_idx[i] for i in f["source_turns"] if i in by_idx))
        if sources and f["text"].strip():
            facts.append({**f, "source_turns": sources})
    return facts, res
