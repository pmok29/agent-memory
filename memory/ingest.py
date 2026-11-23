"""Ingest sessions into a namespace: raw turns -> facts -> supersession -> FTS + embeddings.

Incremental: new sessions are checked for supersession against every fact already stored in the namespace.
"""
from __future__ import annotations

import asyncio
from itertools import groupby

import numpy as np

from memory.data import Turn
from memory.embed import Embedder
from memory.extract import extract_session
from memory.llm import LLM, cost_usd
from memory.store import Store
from memory.supersede import candidates, check_session


async def ingest(store: Store, llm: LLM, embedder: Embedder, ns: str, turns: list[Turn], cfg: dict) -> dict:
    """Ingest turns (whole sessions). All LLM calls happen before any write, so a failure leaves the
    namespace untouched and a rerun redoes the batch (cached calls are free). Returns this batch's usage."""
    new_turns = store.new_turns(ns, turns)
    if not new_turns:
        return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "n_facts": 0}
    models = cfg["models"]
    sessions = [list(g) for _, g in groupby(new_turns, key=lambda t: t.session_alias)]

    # 1. Extract facts per session (parallel; prompts are content-only, so shared sessions hit the cache).
    extracted = await asyncio.gather(*(extract_session(llm, models, s) for s in sessions))
    existing = store.get_facts(ns)
    next_id = len(existing)
    new_facts, new_ids_by_session = [], []
    for sess, (facts, _) in zip(sessions, extracted):
        ids = []
        for f in facts:
            fid = f"F{next_id}"
            next_id += 1
            ids.append(fid)
            new_facts.append({**f, "fact_id": fid, "valid_from": sess[0].session_date,
                              "session_order": int(sess[0].session_alias[1:])})
        new_ids_by_session.append(ids)

    # 2. Embed new facts and turns (local model, cached by content).
    fact_vecs = await embedder.encode([f["text"] for f in new_facts])
    turn_vecs = await embedder.encode([t.content for t in new_turns])

    # 3. Supersession against all earlier facts (stored + new), one LLM call per session with candidates.
    all_facts = existing + new_facts
    old_ids, old_vecs = store.get_embeddings(ns, "fact")
    vec_by_id = dict(zip(old_ids, old_vecs)) | dict(zip((f["fact_id"] for f in new_facts), fact_vecs))
    all_vecs = np.stack([vec_by_id[f["fact_id"]] for f in all_facts]) if all_facts else np.zeros((0, embedder.dim))
    cands = candidates(all_facts, all_vecs, {f["fact_id"] for f in new_facts}, cfg["supersede"]["threshold"])
    by_id = {f["fact_id"]: f for f in all_facts}
    checked = await asyncio.gather(*(check_session(llm, models, ids, cands, by_id) for ids in new_ids_by_session))
    pairs = [(old, new, by_id[new]["valid_from"]) for ps, _ in checked for old, new in ps]

    # 4. Write everything.
    store.add_turns(ns, new_turns)
    store.add_facts(ns, new_facts)
    store.add_embeddings(ns, "fact", [f["fact_id"] for f in new_facts], fact_vecs)
    store.add_embeddings(ns, "turn", [t.turn_id for t in new_turns], turn_vecs)
    store.supersede(ns, pairs)

    results = [res for _, res in extracted] + [res for _, res in checked if res is not None]
    usage = {
        "calls": len(results),
        "input_tokens": sum(r.input_tokens for r in results),
        "output_tokens": sum(r.output_tokens for r in results),
        "cost_usd": sum(cost_usd(cfg["prices"], r.model, r.input_tokens, r.output_tokens) for r in results),
        "n_facts": len(new_facts),
    }
    store.log_ingest(ns, len(sessions), len(new_facts), usage["calls"], usage["input_tokens"],
                     usage["output_tokens"], usage["cost_usd"])
    return usage
