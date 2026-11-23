"""Hybrid retrieval: BM25 (FTS5) + dense over facts and turns, fused with Reciprocal Rank Fusion, then packed
into a token budget. Facts are expanded to their source turns (+-neighbors) for grounding."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from memory.answer import format_turns
from memory.data import Turn
from memory.embed import Embedder
from memory.store import Store

MAX_TURN_CHARS = 2000  # long assistant turns are clipped in the context so one turn can't eat the budget


def est_tokens(text: str) -> int:
    return len(text) // 4 + 1


def clip(t: Turn) -> Turn:
    if len(t.content) <= MAX_TURN_CHARS:
        return t
    return Turn(**{**t.__dict__, "content": t.content[:MAX_TURN_CHARS] + " [...]"})


def rrf(ranked_lists: list[list], k: int) -> list:
    scores: dict = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda x: -scores[x])


def dense_top(ids: list[str], vecs: np.ndarray, qvec: np.ndarray, k: int) -> list[str]:
    if not ids:
        return []
    sims = vecs @ qvec
    return [ids[i] for i in np.argsort(-sims)[:k]]


@dataclass
class Retrieved:
    context: str
    fact_ids: list[str] = field(default_factory=list)
    turn_ids: list[str] = field(default_factory=list)
    fact_sources: dict[str, list[str]] = field(default_factory=dict)
    tokens: int = 0


def pack(facts: list[dict], fact_order: list[str], turns_by_id: dict[str, Turn], ranked: list[tuple[str, str]],
         budget: int, neighbors: int, show_superseded: bool) -> Retrieved:
    """Greedily add ranked items (('fact'|'turn', id)) while they fit in the token budget."""
    fact_by_id = {f["fact_id"]: f for f in facts}
    order = list(turns_by_id)  # chronological
    pos = {tid: i for i, tid in enumerate(order)}
    chosen_facts: list[str] = []
    chosen_turns: set[str] = set()
    used = 0

    def fact_line(f: dict) -> str:
        line = f"[{f['fact_id']}] ({f['valid_from']}) {f['text']}"
        if show_superseded and f["superseded_by"]:
            line += f" [SUPERSEDED on {f['superseded_at']} by {f['superseded_by']}]"
        return line

    for kind, item_id in ranked:
        if kind == "fact":
            f = fact_by_id[item_id]
            near = {order[j] for t in f["source_turns"] if t in pos
                    for j in range(max(0, pos[t] - neighbors), min(len(order), pos[t] + neighbors + 1))}
            add_turns = near - chosen_turns
            cost = est_tokens(fact_line(f)) + sum(est_tokens(clip(turns_by_id[t]).content) + 8 for t in add_turns)
        else:
            add_turns = {item_id} - chosen_turns
            cost = sum(est_tokens(clip(turns_by_id[t]).content) + 8 for t in add_turns)
        if used + cost > budget:
            continue
        used += cost
        if kind == "fact":
            chosen_facts.append(item_id)
        chosen_turns |= add_turns

    turns = [clip(turns_by_id[t]) for t in order if t in chosen_turns]
    shown = [fact_by_id[i] for i in fact_order if i in set(chosen_facts)]
    parts = []
    if shown:
        parts.append("## Extracted facts (date = when it was said)\n" + "\n".join(fact_line(f) for f in shown))
    if turns:
        parts.append("## Conversation excerpts\n" + format_turns(turns))
    return Retrieved("\n\n".join(parts), [f["fact_id"] for f in shown], [t.turn_id for t in turns],
                     {f["fact_id"]: f["source_turns"] for f in shown}, used)


async def retrieve(store: Store, embedder: Embedder, ns: str, question: str, cfg: dict) -> Retrieved:
    r, flags = cfg["retrieval"], cfg["ours"]
    k = r["k"]
    qvec = (await embedder.encode([question]))[0]
    lists: list[list[tuple[str, str]]] = []

    turn_ids, turn_vecs = store.get_embeddings(ns, "turn")
    lists.append([("turn", i) for i in dense_top(turn_ids, turn_vecs, qvec, k)])
    if flags["bm25"]:
        lists.append([("turn", i) for i in store.bm25(ns, "fts_turns", question, k)])

    facts = store.get_facts(ns) if flags["facts"] else []
    if facts:
        fact_ids, fact_vecs = store.get_embeddings(ns, "fact")
        lists.append([("fact", i) for i in dense_top(fact_ids, fact_vecs, qvec, k)])
        if flags["bm25"]:
            lists.append([("fact", i) for i in store.bm25(ns, "fts_facts", question, k)])

    turns_by_id = {t.turn_id: t for t in store.get_turns(ns)}
    return pack(facts, [f["fact_id"] for f in facts], turns_by_id, rrf(lists, r["rrf_k"]),
                r["budget_tokens"], r["neighbors"], show_superseded=flags["supersession"])
