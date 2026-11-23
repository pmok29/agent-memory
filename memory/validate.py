"""Citation validator (code, not prompt): every claim must cite at least one id that was in the retrieved context."""
from __future__ import annotations

from memory.answer import split_ids
from memory.data import ABSTAIN_ANSWER


def validate(out: dict, allowed: set[str]) -> tuple[dict, list[dict]]:
    """Return (validated output, dropped claims).

    Invalid citations are removed from each claim; claims left with none are dropped. If any claim was dropped,
    the answer is rebuilt from the supported claims, so everything shown is cited. If none remain, abstain.
    """
    kept, dropped = [], []
    for c in out["claims"]:
        cites = [i for i in split_ids(c["citations"]) if i in allowed]
        (kept if cites else dropped).append({**c, "citations": cites} if cites else c)
    if out["abstain"]:  # keep the model's own abstention wording (it may say what *was* mentioned)
        return {**out, "claims": kept}, dropped
    if not kept:
        return {"answer": ABSTAIN_ANSWER, "claims": [], "abstain": True}, dropped
    answer = out["answer"] if not dropped else " ".join(c["text"] for c in kept)
    return {"answer": answer, "claims": kept, "abstain": False}, dropped
