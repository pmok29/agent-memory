"""Supersession: mark an older fact as superseded when a later fact updates it. History is kept.

For each session, every new fact is paired with candidate older facts: same normalised (entity, attribute),
or embedding similarity >= threshold. One LLM call per session decides which candidates are really updated.
Sessions are independent given the extracted facts, so the calls run in parallel.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from memory.llm import LLM, LLMResult

MAX_CANDIDATES = 5

SYSTEM = """You maintain a user's long-term memory. For each NEW fact you are shown OLD facts from earlier
conversations. Say which OLD facts the NEW fact updates, i.e. the OLD fact is no longer true or current
because of the NEW one (a changed value: moved city, new job, new count, changed preference, plan cancelled).

Do NOT mark facts that can both be true (two different hobbies, two different trips, an extra pet).
Return only real updates; most candidates are not updates."""

SCHEMA = {
    "type": "object",
    "properties": {
        "updates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "new": {"type": "string"},
                    "old": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["new", "old"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["updates"],
    "additionalProperties": False,
}


def norm_key(entity: str, attribute: str) -> tuple[str, str]:
    clean = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return clean(entity), clean(attribute)


def candidates(facts: list[dict], vecs: np.ndarray, new_ids: set[str], threshold: float) -> dict[str, list[str]]:
    """new fact_id -> up to MAX_CANDIDATES facts from earlier sessions: same key first, then most similar."""
    new_idx = [i for i, f in enumerate(facts) if f["fact_id"] in new_ids]
    if not new_idx:
        return {}
    order = np.array([f["session_order"] for f in facts])
    keys = [norm_key(f["entity"], f["attribute"]) for f in facts]
    by_key: dict[tuple, list[int]] = defaultdict(list)
    for j, key in enumerate(keys):
        by_key[key].append(j)
    sims = vecs[new_idx] @ vecs.T  # (new, all)
    sims[order[None, :] >= order[new_idx][:, None]] = -np.inf  # only facts from earlier sessions
    out: dict[str, list[str]] = {}
    for row, i in enumerate(new_idx):
        same_key = [j for j in by_key[keys[i]] if order[j] < order[i]]
        top = np.argsort(-sims[row])[:MAX_CANDIDATES]
        similar = [j for j in top if sims[row, j] >= threshold]
        picked = list(dict.fromkeys(same_key + similar))[:MAX_CANDIDATES]
        if picked:
            out[facts[i]["fact_id"]] = [facts[j]["fact_id"] for j in picked]
    return out


async def check_session(llm: LLM, models: dict, new_ids: list[str], cands: dict[str, list[str]],
                        by_id: dict[str, dict]) -> tuple[list[tuple[str, str]], LLMResult | None]:
    """Ask which candidate pairs are real updates. Returns [(old_id, new_id)]."""
    blocks = []
    for nid in new_ids:
        if nid not in cands:
            continue
        n = by_id[nid]
        olds = "\n".join(f"  OLD {o} ({by_id[o]['valid_from']}): {by_id[o]['text']}" for o in cands[nid])
        blocks.append(f"NEW {nid} ({n['valid_from']}): {n['text']}\n{olds}")
    if not blocks:
        return [], None
    res = await llm.complete(models["extract"], "\n\n".join(blocks), system=SYSTEM, schema=SCHEMA,
                             thinking=models["thinking"])
    pairs = []
    for u in res.json()["updates"]:
        allowed = set(cands.get(u["new"], []))
        pairs += [(o, u["new"]) for o in u["old"] if o in allowed]
    return pairs, res
