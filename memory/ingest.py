"""Ingest sessions into a namespace: raw turns -> facts -> supersession -> FTS + embeddings.

Incremental: new sessions are checked for supersession against every fact already stored in the namespace.
All LLM calls happen before the single write transaction, so a failure leaves the namespace untouched and a
rerun redoes the batch (cached calls are free).
"""
from __future__ import annotations

import asyncio
from itertools import groupby

import numpy as np

from memory.data import Turn
from memory.embed import Embedder
from memory.extract import extract_session
from memory.llm import LLM, usage
from memory.store import Store
from memory.supersede import candidates, check_session


async def ingest(store: Store, llm: LLM, embedder: Embedder, ns: str, turns: list[Turn], cfg: dict) -> dict:
    """Ingest turns (whole sessions). Returns this batch's usage (zeros if nothing was new)."""
    new_turns = store.new_turns(ns, turns)
    if not new_turns:
        return {**usage([], cfg["prices"]), "extract_failed": 0, "n_facts": 0}
    models = cfg["models"]
    sessions = [list(g) for _, g in groupby(new_turns, key=lambda t: t.session_idx)]

    # Turn embeddings don't depend on extraction: compute them while the LLM calls are in flight.
    turn_vecs_task = asyncio.create_task(embedder.encode([t.content for t in new_turns]))
    try:
        extracted = await asyncio.gather(*(extract_session(llm, models, s) for s in sessions))
    except BaseException:
        turn_vecs_task.cancel()
        raise

    existing = store.get_facts(ns)
    new_facts, new_ids_by_session = [], []
    for sess, (facts, _) in zip(sessions, extracted):
        ids = []
        for f in facts or []:
            ids.append(f"F{len(existing) + len(new_facts)}")
            new_facts.append({**f, "fact_id": ids[-1], "valid_from": sess[0].session_date,
                              "session_order": sess[0].session_idx})
        new_ids_by_session.append(ids)
    fact_vecs = await embedder.encode([f["text"] for f in new_facts])

    # Supersession against all earlier facts (stored + new): one LLM call per session that has candidates.
    all_facts = existing + new_facts
    old_ids, old_vecs = store.get_embeddings(ns, "fact")
    vec_by_id = dict(zip(old_ids, old_vecs)) | dict(zip((f["fact_id"] for f in new_facts), fact_vecs))
    all_vecs = np.stack([vec_by_id[f["fact_id"]] for f in all_facts]) if all_facts else np.zeros((0, embedder.dim))
    cands = await asyncio.to_thread(candidates, all_facts, all_vecs, {f["fact_id"] for f in new_facts},
                                    cfg["supersede"]["threshold"])
    by_id = {f["fact_id"]: f for f in all_facts}
    checked = await asyncio.gather(*(check_session(llm, models, ids, cands, by_id) for ids in new_ids_by_session))
    supersessions = [(old, new, by_id[new]["valid_from"]) for pairs, _ in checked for old, new in pairs]

    results = [res for _, res in extracted] + [res for _, res in checked if res is not None]
    batch = usage(results, cfg["prices"]) | {"extract_failed": sum(facts is None for facts, _ in extracted)}
    store.commit_ingest(ns, new_turns, new_facts, await turn_vecs_task, fact_vecs, supersessions, batch)
    return {**batch, "n_facts": len(new_facts)}
