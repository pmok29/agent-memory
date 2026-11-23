"""Citation validator (code, not prompt): every claim must cite at least one id that was in the retrieved context."""
from __future__ import annotations

from memory.answer import split_ids
from memory.data import ABSTAIN_ANSWER


def validate(out: dict, allowed: set[str]) -> tuple[dict, list[dict]]:
    """Return (validated output, dropped claims).

    Invalid citations are removed from each claim and claims left with none are dropped. The model's answer text
    is kept; if it was not abstaining and no supported claim remains, the answer becomes the abstention answer.
    """
    kept, dropped = [], []
    for c in out["claims"]:
        cites = [i for i in split_ids(c["citations"]) if i in allowed]
        if cites:
            kept.append({**c, "citations": cites})
        else:
            dropped.append(c)
    if not kept and not out["abstain"]:
        return {"answer": ABSTAIN_ANSWER, "claims": [], "abstain": True}, dropped
    return {**out, "claims": kept}, dropped
