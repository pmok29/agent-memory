"""Shared cited-answer prompt. Every system (FC, RAG, Mem0, ours) uses this; only the context block differs."""
from __future__ import annotations

from itertools import groupby

from memory.data import Turn
from memory.llm import LLM, LLMResult

SYSTEM = """You are a personal assistant with memory of your past conversations with the user.
Answer the user's question using ONLY the memory provided. Each memory item has an id in square brackets,
like [S3:T4] (session 3, turn 4) or [F12] (an extracted fact).

Fill the JSON fields in order:
1. reasoning: brief notes. Which memory ids are relevant, what they say, and how they answer the question
   (do any date arithmetic or counting here). Keep it short.
2. claims: the answer split into atomic claims, each citing the id(s) of the memory items that support it.
3. answer: the final answer to the user's question, consistent with the claims.
4. abstain: true only if the memory does not contain the answer.

Rules:
- Cite only ids that appear in the memory. Never invent ids.
- Use the dates shown to reason about time. "Today" is the question date.
- If several memories disagree, prefer the most recent one unless the question asks about the past.
- A request for a recommendation, suggestion or advice is not a lookup. Answer it with concrete suggestions
  tailored to what the memory shows about the user: preferences, interests, past experiences, likes and dislikes,
  constraints, even from a different trip or topic. Claims state those relevant memories, with citations; the
  answer explains how the suggestions fit them. Do not abstain because the exact topic is not in memory.
- For factual questions about the user's own life or past conversations: if the memory does not contain the answer, set abstain to true, give no claims, and say that the information
  was not mentioned (you may say what related information was mentioned)."""

# Field order matters under constrained decoding: the model writes reasoning and evidence before committing to an
# answer. With "answer" first, a small model copied the abstention phrase without reading the memory.
SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
        "answer": {"type": "string"},
        "abstain": {"type": "boolean"},
    },
    "required": ["reasoning", "claims", "answer", "abstain"],
    "additionalProperties": False,
}


def format_turns(turns: list[Turn]) -> str:
    """Render turns grouped by session, each labelled with its citation id."""
    blocks = []
    for (alias, date), group in groupby(turns, key=lambda t: (t.session_alias, t.session_date)):
        lines = [f"[{t.turn_id}] {t.role}: {t.content}" for t in group]
        blocks.append(f"### Session {alias} ({date})\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def format_fact(f: dict, show_superseded: bool = True) -> str:
    line = f"[{f['fact_id']}] ({f['valid_from']}) {f['text']}"
    if show_superseded and f["superseded_by"]:
        line += f" [SUPERSEDED on {f['superseded_at']} by {f['superseded_by']}]"
    return line


def build_prompt(question: str, question_date: str, context: str) -> str:
    return f"<memory>\n{context}\n</memory>\n\nQuestion date: {question_date}\nQuestion: {question}"


async def answer(llm: LLM, models: dict, question: str, question_date: str, context: str) -> tuple[dict, LLMResult]:
    prompt = build_prompt(question, question_date, context)
    res = await llm.complete(models["answer"], prompt, system=SYSTEM, schema=SCHEMA, thinking=models["thinking"])
    return res.json(), res


def split_ids(citations: list[str]) -> list[str]:
    """Normalise citation strings: '[S1:T0], S1:T2' -> ['S1:T0', 'S1:T2']."""
    return [p.strip("[] ") for c in citations for p in c.split(",") if p.strip("[] ")]


def cited_turn_ids(claims: list[dict], valid_turns: set[str], fact_sources: dict[str, list[str]] | None = None) -> tuple[list[str], list[str]]:
    """Flatten claim citations to turn ids (fact ids expand through fact_sources).
    Returns (valid turn ids, invalid ids) so made-up citations are counted, never credited."""
    fact_sources = fact_sources or {}
    valid, invalid = [], []
    for cid in split_ids([c for claim in claims for c in claim["citations"]]):
        for tid in fact_sources.get(cid, [cid]):
            (valid if tid in valid_turns else invalid).append(tid)
    return list(dict.fromkeys(valid)), list(dict.fromkeys(invalid))
