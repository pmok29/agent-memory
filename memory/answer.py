"""Shared cited-answer prompt. Every system (FC, RAG, Mem0, ours) uses this; only the context block differs."""
from __future__ import annotations

from itertools import groupby

from memory.data import ABSTAIN_ANSWER, Turn
from memory.llm import LLM, LLMResult

SYSTEM = f"""You are a personal assistant with memory of your past conversations with the user.
Answer the user's question using ONLY the memory provided. Each memory item has an id in square brackets,
like [S3:T4] (session 3, turn 4) or [F12] (an extracted fact).

Rules:
- Split your answer into atomic claims. Every claim must cite the id(s) of the memory items that support it.
- Cite only ids that appear in the memory. Never invent ids.
- Use the dates shown to reason about time. "Today" is the question date.
- If several memories disagree, prefer the most recent one unless the question asks about the past.
- If the memory does not contain the answer, set "abstain" to true, give no claims, and answer exactly:
  "{ABSTAIN_ANSWER}\""""

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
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
        "abstain": {"type": "boolean"},
    },
    "required": ["answer", "claims", "abstain"],
    "additionalProperties": False,
}


def format_turns(turns: list[Turn]) -> str:
    """Render turns grouped by session, each labelled with its citation id."""
    blocks = []
    for (alias, date), group in groupby(turns, key=lambda t: (t.session_alias, t.session_date)):
        lines = [f"[{t.turn_id}] {t.role}: {t.content}" for t in group]
        blocks.append(f"### Session {alias} ({date})\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def build_prompt(question: str, question_date: str, context: str) -> str:
    return f"<memory>\n{context}\n</memory>\n\nQuestion date: {question_date}\nQuestion: {question}"


async def answer(llm: LLM, model: str, question: str, question_date: str, context: str) -> tuple[dict, LLMResult]:
    res = await llm.complete(model, build_prompt(question, question_date, context), system=SYSTEM, schema=SCHEMA)
    return res.json(), res


def cited_turn_ids(claims: list[dict], fact_sources: dict[str, list[str]] | None = None) -> list[str]:
    """Flatten claim citations to turn ids, expanding fact ids through fact_sources. Unknown ids are kept as-is."""
    out: list[str] = []
    for c in claims:
        for cid in c["citations"]:
            cid = cid.strip("[] ")
            out.extend((fact_sources or {}).get(cid, [cid]))
    return list(dict.fromkeys(out))
