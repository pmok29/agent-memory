"""Config and LongMemEval loading, plus the canonical turn-id scheme shared by every system."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

ABSTAIN_ANSWER = "The information is not mentioned in our past conversations."


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    """Load YAML. A config with `extends: <path>` is deep-merged over that base (used for ablations)."""
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("extends", None)
    return _merge(load_config(base), cfg) if base else cfg


@lru_cache(maxsize=2)
def _load_json(path: str) -> list[dict]:
    return json.loads(Path(path).read_text())


def load_dataset(cfg: dict, verify: bool = False) -> dict[str, dict]:
    """Return {question_id: item}. With verify=True, check the file hash pinned in config."""
    ds = cfg["dataset"]
    path = ds["local_path"]
    if verify:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != ds["sha256"]:
            raise ValueError(f"{path} sha256 {digest} != pinned {ds['sha256']}")
    return {q["question_id"]: q for q in _load_json(path)}


def read_jsonl(path: Path) -> list[dict]:
    """Parse a jsonl file, skipping a partial line left by an interrupted write."""
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def load_subset(cfg: dict) -> list[str]:
    return json.loads(Path(cfg["subset"]).read_text())


def is_abstention(question_id: str) -> bool:
    return question_id.endswith("_abs")


@dataclass(frozen=True)
class Turn:
    turn_id: str  # "S{i}:T{j}" — i = chronological session index in this haystack, j = turn index
    session_alias: str  # "S{i}"
    session_id: str  # original LongMemEval session id
    session_date: str
    idx: int
    role: str
    content: str
    has_answer: bool


def sessions_chronological(item: dict) -> list[tuple[str, str, list[dict]]]:
    """(session_id, date, turns) sorted by date. Dates are 'YYYY/MM/DD (Day) HH:MM' so they sort as strings."""
    rows = zip(item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"])
    return sorted(rows, key=lambda r: r[1])


def alias_map(item: dict) -> dict[str, str]:
    """session alias ("S3") -> original session id."""
    return {f"S{i}": sid for i, (sid, _, _) in enumerate(sessions_chronological(item))}


def iter_turns(item: dict):
    for i, (sid, date, turns) in enumerate(sessions_chronological(item)):
        for j, t in enumerate(turns):
            yield Turn(f"S{i}:T{j}", f"S{i}", sid, date, j, t["role"], t["content"], bool(t.get("has_answer")))
