"""Hybrid retrieval: BM25 (FTS5) + dense over facts and turns, fused with Reciprocal Rank Fusion, then packed
into a token budget. Facts are expanded to their source turns (+-neighbors) for grounding."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from memory.answer import format_fact, format_turns
from memory.data import Turn
from memory.embed import Embedder
from memory.store import Store

# Long assistant turns are clipped in the context so one turn can't eat the budget. The embedder already
# truncates at ~512 tokens (about this many characters), so dense retrieval sees roughly the same text.
MAX_TURN_CHARS = 2000
TURN_OVERHEAD_TOKENS = 8  # id label, role and newline


def est_tokens(text: str) -> int:
    return len(text) // 4 + 1


def clip(t: Turn) -> Turn:
    if len(t.content) <= MAX_TURN_CHARS:
        return t
    return dataclasses.replace(t, content=t.content[:MAX_TURN_CHARS] + " [...]")


def rrf(ranked_lists: list[list], k: int) -> list:
    scores: dict = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda x: -scores[x])


def dense_top(ids: list[str], vecs: np.ndarray, qvec: np.ndarray, k: int) -> list[str]:
    if not ids:
        return []
    return [ids[i] for i in np.argsort(-(vecs @ qvec))[:k]]


@dataclass
class Retrieved:
    context: str
    turn_ids: list[str]
    fact_sources: dict[str, list[str]]  # shown fact id -> its source turn ids
    tokens: int

    @property
    def allowed_ids(self) -> set[str]:
        return set(self.fact_sources) | set(self.turn_ids)


def pack(facts: list[dict], turns: list[Turn], ranked: list[tuple[str, str]], budget: int, neighbors: int = 0,
         show_superseded: bool = True) -> Retrieved:
    """Greedily add ranked ('fact'|'turn', id) items while they fit the token budget.
    turns must be chronological; a fact brings its source turns +-neighbors with it."""
    clipped = {t.turn_id: clip(t) for t in turns}
    order = list(clipped)
    pos = {tid: i for i, tid in enumerate(order)}
    fact_by_id = {f["fact_id"]: f for f in facts}
    turn_cost = lambda tids: sum(est_tokens(clipped[t].content) + TURN_OVERHEAD_TOKENS for t in tids)
    chosen_facts: set[str] = set()
    chosen_turns: set[str] = set()
    used = 0
    for kind, item_id in ranked:
        if kind == "fact":
            f = fact_by_id[item_id]
            near = {order[j] for t in f["source_turns"] if t in pos
                    for j in range(max(0, pos[t] - neighbors), min(len(order), pos[t] + neighbors + 1))}
            head = est_tokens(format_fact(f, show_superseded))
        else:
            near, head = {item_id}, 0
        add = near - chosen_turns
        cost = head + turn_cost(add)
        if used + cost > budget:
            continue
        used += cost
        chosen_turns |= add
        if kind == "fact":
            chosen_facts.add(item_id)

    shown = [f for f in facts if f["fact_id"] in chosen_facts]
    shown_turns = [clipped[t] for t in order if t in chosen_turns]
    parts = []
    if shown:
        parts.append("## Extracted facts (date = when it was said)\n"
                     + "\n".join(format_fact(f, show_superseded) for f in shown))
    if shown_turns:
        parts.append("## Conversation excerpts\n" + format_turns(shown_turns))
    return Retrieved("\n\n".join(parts), [t.turn_id for t in shown_turns],
                     {f["fact_id"]: f["source_turns"] for f in shown}, used)


async def retrieve(store: Store, embedder: Embedder, ns: str, question: str, cfg: dict) -> Retrieved:
    r, flags = cfg["retrieval"], cfg["ours"]
    qvec = (await embedder.encode([question]))[0]
    facts = store.get_facts(ns) if flags["facts"] else []
    lists: list[list[tuple[str, str]]] = []
    for kind in ("turn", "fact") if facts else ("turn",):
        ids, vecs = store.get_embeddings(ns, kind)
        lists.append([(kind, i) for i in dense_top(ids, vecs, qvec, r["k"])])
        if flags["bm25"]:
            lists.append([(kind, i) for i in store.bm25(ns, kind, question, r["k"])])
    return pack(facts, store.get_turns(ns), rrf(lists, r["rrf_k"]), r["budget_tokens"], r["neighbors"],
                show_superseded=flags["supersession"])
